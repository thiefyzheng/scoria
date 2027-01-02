#!/usr/bin/env python3
"""Offline KVBits (arXiv:2612.40502) cross-layer INT4 KV codec trainer for Qwen4-35B-A3B.

Implements the core KVBits initialization & calibration pipeline:
  1. Per-layer K/V mean removal (mu_K, mu_V).
  2. Cyclic-sector SVD/ridge projection into C=4096 shared INT4 coordinates
     (G_SHARED=256 global cross-layer modes + B_SECTOR=1280 depth-local cyclic-sector
      modes per layer -> R_LAYER=1536 coords/layer = 768 B/tok/layer).
  3. Simulated offset-binary INT4 quantization (q in [-7..7], per-token fp16 alpha)
     and closed-form ridge refit of W_dec_K, W_dec_V against quantized INT4 codes.
  4. Binary .kvbits codec writer/reader matching src/kernels/kvbits.h exact tensor layout.

Usage:
  python tools/train_kvbits.py --self-test
  python tools/train_kvbits.py --input kv_dump.npz --output qwen4.kvbits [--ridge 1e-3] [--torch]
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Must match src/kernels/kvbits.h exactly.
NL = 10
NH = 16
NKV = 2
QH = NH // NKV
HD = 256
KV_DIM_LAYER = NKV * 2 * HD  # 1024 (K then V)
C = 4096
G_SHARED = 256
C_RING = C - G_SHARED        # 3840
B_SECTOR = 1280
SECTOR_STRIDE = C_RING // NL # 384
R_LAYER = G_SHARED + B_SECTOR  # 1536
SINK = 4
WINDOW = 128
EXACT_CAP = SINK + WINDOW

MAGIC = b"KVBT"
FORMAT_VERSION = 1


def sector_coord_indices(layer: int) -> np.ndarray:
    """Return global code coordinate indices [0..C-1] for layer's R_LAYER slice."""
    g = np.arange(G_SHARED, dtype=np.int32)
    ring = G_SHARED + ((layer * SECTOR_STRIDE + np.arange(B_SECTOR, dtype=np.int32)) % C_RING)
    return np.concatenate([g, ring])


def quantize_int4_sim(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate offset-binary signed INT4 [-7..7] quantization with per-token fp16 alpha."""
    amax = np.max(np.abs(z), axis=-1)
    alpha = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float16)
    alpha_f = alpha.astype(np.float32)
    q = np.rint(z / alpha_f[:, None]).astype(np.int32)
    q = np.clip(q, -7, 7).astype(np.int8)
    z_q = q.astype(np.float32) * alpha_f[:, None]
    return q, alpha, z_q


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack signed INT4 q [N, C] in [-7..7] into uint32 [N, C//8] offset-binary nibbles."""
    n, c = q.shape
    assert c == C
    u = (q.astype(np.uint32) + 8).reshape(n, C // 8, 8)
    out = np.zeros((n, C // 8), dtype=np.uint32)
    for i in range(8):
        out |= u[:, :, i] << (4 * i)
    return out


def _svd_top(x: np.ndarray, k: int, use_torch: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Return (U [N,k], Vt [k,D]) for top-k singular directions of centered matrix x [N,D]."""
    n, d = x.shape
    k_eff = min(k, n, d)
    if use_torch:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        xt = torch.from_numpy(x.astype(np.float32)).to(dev)
        u, s, vh = torch.linalg.svd(xt, full_matrices=False)
        u_np = (u[:, :k_eff] * s[:k_eff]).cpu().numpy()
        vt_np = vh[:k_eff].cpu().numpy()
    else:
        u, s, vt = np.linalg.svd(x.astype(np.float32), full_matrices=False)
        u_np = u[:, :k_eff] * s[:k_eff]
        vt_np = vt[:k_eff]
    if k_eff < k:
        u_pad = np.zeros((n, k), dtype=np.float32)
        vt_pad = np.zeros((k, d), dtype=np.float32)
        u_pad[:, :k_eff] = u_np
        vt_pad[:k_eff] = vt_np
        return u_pad, vt_pad
    return u_np.astype(np.float32), vt_np.astype(np.float32)


def fit_kvbits_codec(
    kv_data: np.ndarray,
    ridge: float = 1e-2,
    use_torch: bool = False,
) -> Dict[str, np.ndarray]:
    """Fit KVBits cyclic-sector linear codec on kv_data [N, NL, KV_DIM_LAYER].

    Returns dict matching src/kernels/kvbits.h layouts:
      mu_K    [NL, NKV, HD]            float32
      mu_V    [NL, NKV, HD]            float32
      W_enc   [NL, R_LAYER, KV_DIM_LAYER] float16
      W_dec_K [NL, NKV, HD, R_LAYER]   float16
      W_dec_V [NL, NKV, HD, R_LAYER]   float16
    """
    assert kv_data.ndim == 3 and kv_data.shape[1] == NL and kv_data.shape[2] == KV_DIM_LAYER
    n = kv_data.shape[0]
    kv = kv_data.astype(np.float32)

    mu_k = kv[:, :, : NKV * HD].mean(axis=0).reshape(NL, NKV, HD)
    mu_v = kv[:, :, NKV * HD :].mean(axis=0).reshape(NL, NKV, HD)
    xc = np.empty_like(kv)
    xc[:, :, : NKV * HD] = kv[:, :, : NKV * HD] - mu_k.reshape(1, NL, NKV * HD)
    xc[:, :, NKV * HD :] = kv[:, :, NKV * HD :] - mu_v.reshape(1, NL, NKV * HD)

    # 1. Global shared G_SHARED=256 PCA across all NL layers concatenated.
    x_all = xc.reshape(n, NL * KV_DIM_LAYER)
    _, vt_global = _svd_top(x_all, G_SHARED, use_torch=use_torch)
    w_enc = np.zeros((NL, R_LAYER, KV_DIM_LAYER), dtype=np.float32)
    for l in range(NL):
        w_enc[l, :G_SHARED, :] = vt_global[:, l * KV_DIM_LAYER : (l + 1) * KV_DIM_LAYER]

    # 2. Local residual cyclic-sector basis: project out global coords, fit SECTOR_STRIDE=384
    #    unique ring modes per layer using overlapping B_SECTOR=1280 slots.
    z_glob = x_all @ vt_global.T  # [N, G_SHARED]
    resid_all = x_all - z_glob @ vt_global
    resid_l = resid_all.reshape(n, NL, KV_DIM_LAYER)

    z_raw = np.zeros((n, C), dtype=np.float32)
    z_raw[:, :G_SHARED] = z_glob
    # For each layer l, assign its primary SECTOR_STRIDE modes cleanly into its sector head,
    # while allowing adjacent overlapping layers to share via ridge encoder weights.
    ring_basis = np.zeros((C_RING, KV_DIM_LAYER), dtype=np.float32)
    for l in range(NL):
        _, vt_l = _svd_top(resid_l[:, l, :], SECTOR_STRIDE, use_torch=use_torch)
        s0 = l * SECTOR_STRIDE
        ring_basis[s0 : s0 + SECTOR_STRIDE] = vt_l
        w_enc[l, G_SHARED : G_SHARED + SECTOR_STRIDE, :] = vt_l
        z_raw[:, G_SHARED + s0 : G_SHARED + s0 + SECTOR_STRIDE] = resid_l[:, l, :] @ vt_l.T

    # 3. Quantize z_raw to INT4 [-7..7] with per-token fp16 alpha.
    _, _, z_q = quantize_int4_sim(z_raw)

    # 4. Closed-form ridge refit of per-layer K/V decoders against each layer's sector of z_q.
    w_dec_k = np.zeros((NL, NKV, HD, R_LAYER), dtype=np.float32)
    w_dec_v = np.zeros((NL, NKV, HD, R_LAYER), dtype=np.float32)
    eye_r = np.eye(R_LAYER, dtype=np.float32)
    for l in range(NL):
        idx = sector_coord_indices(l)
        zl = z_q[:, idx]  # [N, R_LAYER]
        # Solve (zl^T zl + ridge * I) W^T = zl^T Y  (use dual form when N < R_LAYER for speed)
        if n < R_LAYER:
            gram = zl @ zl.T + ridge * np.eye(n, dtype=np.float32)
            # Dual ridge solution: W^T = zl^T @ (zl zl^T + lam I)^{-1} Y
            yk = xc[:, l, : NKV * HD]
            yv = xc[:, l, NKV * HD :]
            wk_t = zl.T @ np.linalg.solve(gram, yk)
            wv_t = zl.T @ np.linalg.solve(gram, yv)
        else:
            gram = zl.T @ zl + ridge * eye_r
            yk = xc[:, l, : NKV * HD]
            yv = xc[:, l, NKV * HD :]
            wk_t = np.linalg.solve(gram, zl.T @ yk)
            wv_t = np.linalg.solve(gram, zl.T @ yv)
        w_dec_k[l] = wk_t.T.reshape(NKV, HD, R_LAYER)
        w_dec_v[l] = wv_t.T.reshape(NKV, HD, R_LAYER)

    return {
        "mu_K": mu_k.astype(np.float32),
        "mu_V": mu_v.astype(np.float32),
        "W_enc": w_enc.astype(np.float16),
        "W_dec_K": w_dec_k.astype(np.float16),
        "W_dec_V": w_dec_v.astype(np.float16),
    }


def save_codec(path: Path, codec: Dict[str, np.ndarray]) -> None:
    """Save codec tensors in compact binary format matching src/kernels/kvbits.h."""
    with open(path, "wb") as f:
        header = struct.pack(
            "<4sIIIIIIIII",
            MAGIC, FORMAT_VERSION, NL, NKV, HD, C, G_SHARED, B_SECTOR, SINK, WINDOW,
        )
        f.write(header)
        for key in ("mu_K", "mu_V", "W_enc", "W_dec_K", "W_dec_V"):
            f.write(np.ascontiguousarray(codec[key]).tobytes())


def load_codec(path: Path) -> Dict[str, np.ndarray]:
    """Load binary .kvbits codec and validate header dimensions."""
    with open(path, "rb") as f:
        header = f.read(40)
        magic, ver, nl, nkv, hd, c, g, b, sink, win = struct.unpack("<4sIIIIIIIII", header)
        if magic != MAGIC or ver != FORMAT_VERSION:
            raise ValueError(f"Invalid .kvbits header: magic={magic!r} ver={ver}")
        if (nl, nkv, hd, c, g, b, sink, win) != (NL, NKV, HD, C, G_SHARED, B_SECTOR, SINK, WINDOW):
            raise ValueError("Incompatible .kvbits dimensions")
        codec: Dict[str, np.ndarray] = {}
        codec["mu_K"] = np.frombuffer(f.read(NL * NKV * HD * 4), dtype=np.float32).reshape(NL, NKV, HD).copy()
        codec["mu_V"] = np.frombuffer(f.read(NL * NKV * HD * 4), dtype=np.float32).reshape(NL, NKV, HD).copy()
        codec["W_enc"] = np.frombuffer(f.read(NL * R_LAYER * KV_DIM_LAYER * 2), dtype=np.float16).reshape(NL, R_LAYER, KV_DIM_LAYER).copy()
        codec["W_dec_K"] = np.frombuffer(f.read(NL * NKV * HD * R_LAYER * 2), dtype=np.float16).reshape(NL, NKV, HD, R_LAYER).copy()
        codec["W_dec_V"] = np.frombuffer(f.read(NL * NKV * HD * R_LAYER * 2), dtype=np.float16).reshape(NL, NKV, HD, R_LAYER).copy()
    return codec


def evaluate_codec(codec: Dict[str, np.ndarray], kv_data: np.ndarray) -> Tuple[float, float]:
    """Evaluate mean cosine similarity & attention output rel L2 error on kv_data."""
    n = kv_data.shape[0]
    kv = kv_data.astype(np.float32)
    z_raw = np.zeros((n, C), dtype=np.float32)
    for l in range(NL):
        idx = sector_coord_indices(l)
        mu = np.concatenate([codec["mu_K"][l].reshape(-1), codec["mu_V"][l].reshape(-1)])
        xl = kv[:, l, :] - mu[None, :]
        z_raw[:, idx] += xl @ codec["W_enc"][l].astype(np.float32).T
    _, _, z_q = quantize_int4_sim(z_raw)

    cos_list = []
    attn_errs = []
    rng = np.random.default_rng(7)
    q_test = rng.standard_normal((NH, HD)).astype(np.float32) * 0.5
    scale = 1.0 / np.sqrt(HD)

    for l in range(NL):
        idx = sector_coord_indices(l)
        zl = z_q[:, idx]
        mk = codec["mu_K"][l].astype(np.float32)
        mv = codec["mu_V"][l].astype(np.float32)
        wdk = codec["W_dec_K"][l].astype(np.float32).reshape(NKV * HD, R_LAYER)
        wdv = codec["W_dec_V"][l].astype(np.float32).reshape(NKV * HD, R_LAYER)
        k_hat = (zl @ wdk.T).reshape(n, NKV, HD) + mk[None, :, :]
        v_hat = (zl @ wdv.T).reshape(n, NKV, HD) + mv[None, :, :]
        k_ref = kv[:, l, : NKV * HD].reshape(n, NKV, HD)
        v_ref = kv[:, l, NKV * HD :].reshape(n, NKV, HD)

        r_flat = np.concatenate([k_ref.reshape(n, -1), v_ref.reshape(n, -1)], axis=1)
        h_flat = np.concatenate([k_hat.reshape(n, -1), v_hat.reshape(n, -1)], axis=1)
        cos = np.sum(r_flat * h_flat, axis=1) / (
            np.linalg.norm(r_flat, axis=1) * np.linalg.norm(h_flat, axis=1) + 1e-12
        )
        cos_list.append(float(cos.mean()))

        # Compare attention outputs across all NH heads
        out_ref = np.zeros((NH, HD), dtype=np.float32)
        out_hat = np.zeros((NH, HD), dtype=np.float32)
        for gh in range(NH):
            kvh = gh // QH
            s_ref = (k_ref[:, kvh, :] @ q_test[gh]) * scale
            s_hat = (k_hat[:, kvh, :] @ q_test[gh]) * scale
            p_ref = np.exp(s_ref - s_ref.max()); p_ref /= p_ref.sum()
            p_hat = np.exp(s_hat - s_hat.max()); p_hat /= p_hat.sum()
            out_ref[gh] = p_ref @ v_ref[:, kvh, :]
            out_hat[gh] = p_hat @ v_hat[:, kvh, :]
        rel = float(np.linalg.norm(out_hat - out_ref) / (np.linalg.norm(out_ref) + 1e-12))
        attn_errs.append(rel)

    return float(np.mean(cos_list)), float(np.mean(attn_errs))


def self_test(use_torch: bool = False) -> None:
    rng = np.random.default_rng(2026)
    n_train, n_val = 512, 128
    eff_rank = 384
    # Correlated cross-layer low-rank KV spectrum (power-law singular values matching LLM KV caches)
    spec = (1.0 / (np.arange(1, eff_rank + 1, dtype=np.float32) ** 0.75))
    loadings = rng.standard_normal((eff_rank, NL * KV_DIM_LAYER)).astype(np.float32)
    loadings /= np.linalg.norm(loadings, axis=1, keepdims=True)
    lat_tr = rng.standard_normal((n_train, eff_rank)).astype(np.float32) * spec[None, :]
    lat_va = rng.standard_normal((n_val, eff_rank)).astype(np.float32) * spec[None, :]
    mu = rng.standard_normal((1, NL * KV_DIM_LAYER)).astype(np.float32) * 0.1
    noise_std = 0.004
    kv_tr = (lat_tr @ loadings + mu + rng.standard_normal((n_train, NL * KV_DIM_LAYER)).astype(np.float32) * noise_std).reshape(n_train, NL, KV_DIM_LAYER)
    kv_va = (lat_va @ loadings + mu + rng.standard_normal((n_val, NL * KV_DIM_LAYER)).astype(np.float32) * noise_std).reshape(n_val, NL, KV_DIM_LAYER)

    codec = fit_kvbits_codec(kv_tr, ridge=1e-2, use_torch=use_torch)
    tmp_path = Path("/tmp/kvbits_selftest.kvbits")
    save_codec(tmp_path, codec)
    reloaded = load_codec(tmp_path)
    tmp_path.unlink(missing_ok=True)

    cos_sim, attn_rel = evaluate_codec(reloaded, kv_va)
    fp16_bytes_512k = 524288 * NL * KV_DIM_LAYER * 2
    kvbits_bytes_512k = 524288 * (C // 2 + 2) + NL * EXACT_CAP * KV_DIM_LAYER * 2
    ratio = fp16_bytes_512k / kvbits_bytes_512k
    print(
        f"train_kvbits self-test (N={n_train}/{n_val}, rank={eff_rank}): "
        f"512K_ratio={ratio:.2f}x ({fp16_bytes_512k/1024**3:.2f} GiB -> {kvbits_bytes_512k/1024**3:.2f} GiB) "
        f"cos_sim={cos_sim:.4f} attn_rel_l2={attn_rel:.4f} "
        f"{'PASS' if (cos_sim > 0.98 and attn_rel < 0.05) else 'FAIL'}"
    )
    if not (cos_sim > 0.98 and attn_rel < 0.05):
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline KVBits cyclic-sector INT4 codec trainer")
    ap.add_argument("--input", type=Path, help="Input .npz with key 'kv' shaped [N, 10, 1024]")
    ap.add_argument("--output", type=Path, help="Output .kvbits codec path")
    ap.add_argument("--ridge", type=float, default=1e-2, help="Decoder ridge regularization")
    ap.add_argument("--torch", action="store_true", help="Use PyTorch/ROCm SVD")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic cross-layer SVD self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test(use_torch=args.torch)
        return
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is passed")
    data = np.load(args.input)
    kv = data["kv"]
    codec = fit_kvbits_codec(kv, ridge=args.ridge, use_torch=args.torch)
    save_codec(args.output, codec)
    cos_sim, attn_rel = evaluate_codec(codec, kv)
    print(f"Saved {args.output} | cos_sim={cos_sim:.4f} attn_rel_l2={attn_rel:.4f}")


if __name__ == "__main__":
    main()
