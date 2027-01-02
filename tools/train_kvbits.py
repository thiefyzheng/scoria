#!/usr/bin/env python3
"""Offline KVBits (arXiv:2612.40502) cross-layer INT4 KV codec trainer for Qwen4-35B-A3B.

Implements a 2-stage pipeline:
  Stage 1 — Analytic Initialization:
    1. Per-layer K/V mean removal (mu_K, mu_V).
    2. Cyclic-sector SVD/ridge projection into C=4096 shared INT4 coordinates
       (G_SHARED=256 global cross-layer modes + B_SECTOR=1280 depth-local cyclic-sector
        modes per layer -> R_LAYER=1536 coords/layer = 768 B/tok/layer).
    3. Simulated offset-binary INT4 quantization (q in [-7..7], per-token fp16 alpha)
       and closed-form ridge refit of W_dec_K, W_dec_V against quantized INT4 codes.
  Stage 2 — Optional Self-Distilled Attention KL Healing (--heal-steps > 0, PyTorch/ROCm):
    Optimizes (W_enc, W_dec_K, W_dec_V) jointly with AdamW and STE exact INT4 [-7..7]
    quantization against uncompressed FP16 attention distributions & outputs across all 10 layers.

Supports:
  - .npz files with key 'kv' [N, 10, 1024] (and optional 'q' [Nq, 10, 16, 256])
  - .qkvd binary dumps produced by `scoria-run --dump-kv PATH` (with SCORIA_DUMP_KV_Q=1)
  - --self-test synthetic cross-layer verification

Binary .kvbits output matches src/kernels/kvbits.h exact tensor layout.
"""
from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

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
WINDOW_RING = 160
EXACT_CAP = SINK + WINDOW_RING

MAGIC = b"KVBT"
FORMAT_VERSION = 1
QKVD_MAGIC = b"QKVD"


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


def load_qkvd(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load binary QKVD file emitted by `scoria-run --dump-kv PATH`.

    Header (28 bytes, little-endian): 4s magic, uint32 N, NL, NKV, HD, Nq, NH
    Payload:
      kv: float16 [N, NL, NKV*2*HD]
      q:  float16 [Nq, NL, NH, HD]  (if Nq > 0)
    """
    with open(path, "rb") as f:
        hdr = f.read(28)
        magic, n, nl, nkv, hd, nq, nh = struct.unpack("<4sIIIIII", hdr)
        if magic != QKVD_MAGIC:
            raise ValueError(f"Invalid .qkvd magic: {magic!r}")
        if (nl, nkv, hd, nh) != (NL, NKV, HD, NH):
            raise ValueError(f"Incompatible .qkvd dims: {(nl, nkv, hd, nh)}")
        kv = np.frombuffer(f.read(n * NL * KV_DIM_LAYER * 2), dtype=np.float16).reshape(n, NL, KV_DIM_LAYER).copy()
        q = None
        if nq > 0:
            q = np.frombuffer(f.read(nq * NL * NH * HD * 2), dtype=np.float16).reshape(nq, NL, NH, HD).copy()
    return kv, q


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
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Stage 1: Balanced, orthogonally rotated cyclic-sector linear codec.

    Uses per-layer K/V RMS balancing + random orthogonal rotation R per sector
    (NO noise-amplifying inverse-std whitening), computes actual encoder codes
    z_raw through W_enc, simulates INT4 quantization, and runs closed-form
    ridge refit of W_dec_K / W_dec_V on each layer's sector of z_q.
    """
    assert kv_data.ndim == 3 and kv_data.shape[1] == NL and kv_data.shape[2] == KV_DIM_LAYER
    n = kv_data.shape[0]
    kv = kv_data.astype(np.float32)

    mu_k = kv[:, :, : NKV * HD].mean(axis=0).reshape(NL, NKV, HD)
    mu_v = kv[:, :, NKV * HD :].mean(axis=0).reshape(NL, NKV, HD)
    xc = np.empty_like(kv)
    xc[:, :, : NKV * HD] = kv[:, :, : NKV * HD] - mu_k.reshape(1, NL, NKV * HD)
    xc[:, :, NKV * HD :] = kv[:, :, NKV * HD :] - mu_v.reshape(1, NL, NKV * HD)

    # 1. Per-layer K/V RMS balancing so every layer & K/V shares the INT4 dynamic range equally.
    bal = np.ones((NL, KV_DIM_LAYER), dtype=np.float32)
    xb = np.empty_like(xc)
    for l in range(NL):
        k_rms = float(np.sqrt((xc[:, l, : NKV * HD] ** 2).mean())) + 1e-4
        v_rms = float(np.sqrt((xc[:, l, NKV * HD :] ** 2).mean())) + 1e-4
        bal[l, : NKV * HD] = 1.0 / k_rms
        bal[l, NKV * HD :] = 1.0 / v_rms
        xb[:, l, :] = xc[:, l, :] * bal[l][None, :]

    # 2. Global shared G_SHARED=256 PCA on balanced cross-layer concat -> orthogonal rotate R_g.
    rng = np.random.default_rng(seed)
    x_all = xb.reshape(n, NL * KV_DIM_LAYER)
    _, vt_global = _svd_top(x_all, G_SHARED, use_torch=use_torch)
    R_g, _ = np.linalg.qr(rng.standard_normal((G_SHARED, G_SHARED)).astype(np.float32))
    g_proj = R_g @ vt_global  # [G_SHARED, NL * KV_DIM_LAYER]
    w_enc = np.zeros((NL, R_LAYER, KV_DIM_LAYER), dtype=np.float32)
    for l in range(NL):
        w_enc[l, :G_SHARED, :] = g_proj[:, l * KV_DIM_LAYER : (l + 1) * KV_DIM_LAYER] * bal[l][None, :]

    # 3. Local residual cyclic-sector basis per layer -> orthogonal rotate R_l (preserves exact energy, no noise blowup!).
    z_glob = x_all @ vt_global.T
    resid_l = (x_all - z_glob @ vt_global).reshape(n, NL, KV_DIM_LAYER)
    for l in range(NL):
        _, vt_l = _svd_top(resid_l[:, l, :], SECTOR_STRIDE, use_torch=use_torch)
        R_l, _ = np.linalg.qr(rng.standard_normal((SECTOR_STRIDE, SECTOR_STRIDE)).astype(np.float32))
        vt_gl_l = vt_global[:, l * KV_DIM_LAYER : (l + 1) * KV_DIM_LAYER]
        local_w = R_l @ vt_l
        w_enc[l, G_SHARED : G_SHARED + SECTOR_STRIDE, :] = (
            local_w - (local_w @ vt_gl_l.T) @ vt_gl_l
        ) * bal[l][None, :]

    # 4. Compute ACTUAL encoder output z_raw (zero train/eval mismatch!) and quantize to INT4 [-7..7].
    z_raw = np.zeros((n, C), dtype=np.float32)
    for l in range(NL):
        idx = sector_coord_indices(l)
        z_raw[:, idx] += xc[:, l, :] @ w_enc[l].T
    # Scale z_raw uniformly across all coordinates for better fp16 precision (does not affect relative INT4 levels).
    g_rms = float(np.sqrt((z_raw ** 2).mean())) + 1e-6
    w_enc /= g_rms
    z_raw /= g_rms
    _, _, z_q = quantize_int4_sim(z_raw)

    # 5. Closed-form ridge refit of per-layer K/V decoders against each layer's sector of z_q.
    w_dec_k = np.zeros((NL, NKV, HD, R_LAYER), dtype=np.float32)
    w_dec_v = np.zeros((NL, NKV, HD, R_LAYER), dtype=np.float32)
    eye_r = np.eye(R_LAYER, dtype=np.float32)
    for l in range(NL):
        idx = sector_coord_indices(l)
        zl = z_q[:, idx]
        yk = xc[:, l, : NKV * HD]
        yv = xc[:, l, NKV * HD :]
        if n < R_LAYER:
            gram = zl @ zl.T + ridge * np.eye(n, dtype=np.float32)
            wk_t = zl.T @ np.linalg.solve(gram, yk)
            wv_t = zl.T @ np.linalg.solve(gram, yv)
        else:
            gram = zl.T @ zl + ridge * eye_r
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


def heal_kvbits_torch(
    codec: Dict[str, np.ndarray],
    kv_train: np.ndarray,
    kv_val: np.ndarray,
    q_train: Optional[np.ndarray],
    q_val: Optional[np.ndarray],
    steps: int = 800,
    lr: float = 3e-4,
    batch_kv: int = 512,
    batch_q: int = 64,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """Stage 2: Self-distilled STE INT4 attention KL healing on ROCm/CUDA/CPU."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Healing on {dev}: steps={steps}, lr={lr}, batch_kv={batch_kv}, batch_q={batch_q}, "
          f"N_tr={kv_train.shape[0]}, N_va={kv_val.shape[0]}, real_q={q_train is not None}", flush=True)

    sector_idx = [torch.from_numpy(sector_coord_indices(l)).long().to(dev) for l in range(NL)]
    mu_k = torch.from_numpy(codec["mu_K"].astype(np.float32)).reshape(NL, NKV * HD).to(dev)
    mu_v = torch.from_numpy(codec["mu_V"].astype(np.float32)).reshape(NL, NKV * HD).to(dev)
    mu_all = torch.cat([mu_k, mu_v], dim=-1)  # [NL, KV_DIM_LAYER]

    w_enc = torch.nn.Parameter(torch.from_numpy(codec["W_enc"].astype(np.float32)).to(dev))
    w_dec_k = torch.nn.Parameter(torch.from_numpy(codec["W_dec_K"].astype(np.float32)).reshape(NL, NKV * HD, R_LAYER).to(dev))
    w_dec_v = torch.nn.Parameter(torch.from_numpy(codec["W_dec_V"].astype(np.float32)).reshape(NL, NKV * HD, R_LAYER).to(dev))

    kv_tr = torch.from_numpy(kv_train.astype(np.float32)).to(dev)
    kv_va = torch.from_numpy(kv_val.astype(np.float32)).to(dev)

    # Precompute fallback synthetic queries if capture had no Q tensor
    if q_train is None or q_val is None:
        gen = torch.Generator(device=dev).manual_seed(7)
        q_std = 1.0
        q_tr = torch.randn((256, NL, NH, HD), generator=gen, device=dev) * q_std
        q_va = torch.randn((128, NL, NH, HD), generator=gen, device=dev) * q_std
    else:
        q_tr = torch.from_numpy(q_train.astype(np.float32)).to(dev)
        q_va = torch.from_numpy(q_val.astype(np.float32)).to(dev)

    scale = 1.0 / (HD ** 0.5)

    def encode_ste(kv_b: torch.Tensor) -> torch.Tensor:
        # kv_b: [B, NL, KV_DIM_LAYER]
        b = kv_b.shape[0]
        z_raw = torch.zeros((b, C), dtype=torch.float32, device=dev)
        for l in range(NL):
            xl = kv_b[:, l, :] - mu_all[l].unsqueeze(0)
            z_raw.index_add_(1, sector_idx[l], xl @ w_enc[l].T)
        amax = z_raw.abs().amax(dim=-1, keepdim=True)
        alpha = torch.where(amax > 0.0, amax / 7.0, torch.ones_like(amax))
        q = torch.clamp(torch.round(z_raw / alpha), -7.0, 7.0)
        z_q = q * alpha
        return z_raw + (z_q - z_raw).detach()

    def eval_loss(kv_b: torch.Tensor, q_b: torch.Tensor, compute_cos: bool = False):
        z_q = encode_ste(kv_b)
        b = kv_b.shape[0]
        bq = q_b.shape[0]
        tot_kl = 0.0
        tot_out = 0.0
        tot_kv = 0.0
        cos_sum = 0.0
        for l in range(NL):
            zl = z_q[:, sector_idx[l]]
            k_hat = zl @ w_dec_k[l].T + mu_k[l].unsqueeze(0)
            v_hat = zl @ w_dec_v[l].T + mu_v[l].unsqueeze(0)
            k_ref = kv_b[:, l, : NKV * HD]
            v_ref = kv_b[:, l, NKV * HD :]
            den_k = (k_ref * k_ref).mean() + 1e-8
            den_v = (v_ref * v_ref).mean() + 1e-8
            tot_kv = tot_kv + 0.5 * ((k_hat - k_ref).pow(2).mean() / den_k + (v_hat - v_ref).pow(2).mean() / den_v)
            if compute_cos:
                r_all = kv_b[:, l, :]
                h_all = torch.cat([k_hat, v_hat], dim=-1)
                cos_sum += float(F.cosine_similarity(r_all, h_all, dim=-1).mean().item())

            k_hat_h = k_hat.view(b, NKV, HD)
            v_hat_h = v_hat.view(b, NKV, HD)
            k_ref_h = k_ref.view(b, NKV, HD)
            v_ref_h = v_ref.view(b, NKV, HD)
            # q_b[:, l]: [Bq, NH, HD] -> [NKV, Bq * QH, HD]
            ql = q_b[:, l].view(bq, NKV, QH, HD).permute(1, 0, 2, 3).reshape(NKV, bq * QH, HD)
            kr = k_ref_h.permute(1, 0, 2)  # [NKV, B, HD]
            kh = k_hat_h.permute(1, 0, 2)
            vr = v_ref_h.permute(1, 0, 2)
            vh = v_hat_h.permute(1, 0, 2)
            sr = torch.bmm(ql, kr.transpose(1, 2)) * scale  # [NKV, Bq*QH, B]
            sh = torch.bmm(ql, kh.transpose(1, 2)) * scale
            log_pr = F.log_softmax(sr, dim=-1)
            pr = log_pr.exp()
            log_ph = F.log_softmax(sh, dim=-1)
            kl = (pr * (log_pr - log_ph)).sum(dim=-1).mean()
            out_r = torch.bmm(pr, vr)
            out_h = torch.bmm(log_ph.exp(), vh)
            out_rel = (out_h - out_r).pow(2).mean() / (out_r.pow(2).mean() + 1e-8)
            tot_kl = tot_kl + kl
            tot_out = tot_out + out_rel

        tot_kl = tot_kl / NL
        tot_out = tot_out / NL
        tot_kv = tot_kv / NL
        loss = tot_kl + 2.0 * tot_out + 0.25 * tot_kv
        if compute_cos:
            return loss, float(tot_kl.item()), float(tot_out.sqrt().item()), float(cos_sum / NL)
        return loss, tot_kl, tot_out, tot_kv

    opt = torch.optim.AdamW([w_enc, w_dec_k, w_dec_v], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    def snapshot_codec() -> Dict[str, np.ndarray]:
        return {
            "mu_K": codec["mu_K"].copy(),
            "mu_V": codec["mu_V"].copy(),
            "W_enc": w_enc.detach().cpu().numpy().astype(np.float16),
            "W_dec_K": w_dec_k.detach().cpu().numpy().reshape(NL, NKV, HD, R_LAYER).astype(np.float16),
            "W_dec_V": w_dec_v.detach().cpu().numpy().reshape(NL, NKV, HD, R_LAYER).astype(np.float16),
        }

    with torch.no_grad():
        va_kv_eval = kv_va[: min(1024, kv_va.shape[0])]
        va_q_eval = q_va[: min(128, q_va.shape[0])]
        vloss0, vkl0, vout0, vcos0 = eval_loss(va_kv_eval, va_q_eval, compute_cos=True)
    print(f"  step    0 (SVD init): val_loss={float(vloss0):.4f} kl={vkl0:.4f} attn_rel={vout0:.4f} cos={vcos0:.4f}", flush=True)
    best_val = float(vloss0)
    best_codec = snapshot_codec()

    n_tr = kv_tr.shape[0]
    nq_tr = q_tr.shape[0]
    t0 = time.time()
    for step in range(1, steps + 1):
        idx_k = torch.randint(0, n_tr, (min(batch_kv, n_tr),), device=dev)
        idx_q = torch.randint(0, nq_tr, (min(batch_q, nq_tr),), device=dev)
        opt.zero_grad(set_to_none=True)
        loss, kl, out_mse, kv_mse = eval_loss(kv_tr[idx_k], q_tr[idx_q])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w_enc, w_dec_k, w_dec_v], 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                vl, vkl, vout, vcos = eval_loss(va_kv_eval, va_q_eval, compute_cos=True)
                vl_f = float(vl.item())
            dt = time.time() - t0
            mark = ""
            if vl_f < best_val:
                best_val = vl_f
                best_codec = snapshot_codec()
                mark = " *"
            print(f"  step {step:4d}/{steps} ({dt:5.1f}s): tr_kl={float(kl.detach().item()):.4f} val_loss={vl_f:.4f} "
                  f"kl={vkl:.4f} attn_rel={vout:.4f} cos={vcos:.4f}{mark}", flush=True)
    del kv_tr, kv_va, q_tr, q_va, w_enc, w_dec_k, w_dec_v, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_codec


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


def evaluate_codec(
    codec: Dict[str, np.ndarray],
    kv_data: np.ndarray,
    q_data: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Evaluate mean cosine similarity, attention output rel L2, and attention KL."""
    n = kv_data.shape[0]
    kv = kv_data.astype(np.float32)
    z_raw = np.zeros((n, C), dtype=np.float32)
    for l in range(NL):
        idx = sector_coord_indices(l)
        mu = np.concatenate([codec["mu_K"][l].reshape(-1), codec["mu_V"][l].reshape(-1)])
        xl = kv[:, l, :] - mu[None, :]
        z_raw[:, idx] += xl @ codec["W_enc"][l].astype(np.float32).T
    _, _, z_q = quantize_int4_sim(z_raw)

    cos_list, attn_errs, kl_list = [], [], []
    rng = np.random.default_rng(7)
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

        ql = q_data[:, l].astype(np.float32) if q_data is not None else rng.standard_normal((16, NH, HD)).astype(np.float32) * 0.5
        if ql.shape[0] > 64:
            ql = ql[-64:]
        errs_l, kls_l = [], []
        for gh in range(NH):
            kvh = gh // QH
            sr = (ql[:, gh, :] @ k_ref[:, kvh, :].T) * scale
            sh = (ql[:, gh, :] @ k_hat[:, kvh, :].T) * scale
            sr -= sr.max(axis=-1, keepdims=True)
            sh -= sh.max(axis=-1, keepdims=True)
            pr = np.exp(sr); pr /= pr.sum(axis=-1, keepdims=True)
            ph = np.exp(sh); ph /= ph.sum(axis=-1, keepdims=True)
            kl = np.sum(pr * (np.log(pr + 1e-12) - np.log(ph + 1e-12)), axis=-1).mean()
            out_r = pr @ v_ref[:, kvh, :]
            out_h = ph @ v_hat[:, kvh, :]
            errs_l.append(float(np.linalg.norm(out_h - out_r) / (np.linalg.norm(out_r) + 1e-12)))
            kls_l.append(float(kl))
        attn_errs.append(float(np.mean(errs_l)))
        kl_list.append(float(np.mean(kls_l)))

    return float(np.mean(cos_list)), float(np.mean(attn_errs)), float(np.mean(kl_list))


def self_test(use_torch: bool = False) -> None:
    rng = np.random.default_rng(2026)
    n_train, n_val = 512, 128
    eff_rank = 384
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

    cos_sim, attn_rel, kl = evaluate_codec(reloaded, kv_va)
    fp16_bytes_512k = 524288 * NL * KV_DIM_LAYER * 2
    kvbits_bytes_512k = 524288 * (C // 2 + 2) + NL * EXACT_CAP * KV_DIM_LAYER * 2
    ratio = fp16_bytes_512k / kvbits_bytes_512k
    print(
        f"train_kvbits self-test (N={n_train}/{n_val}, rank={eff_rank}): "
        f"512K_ratio={ratio:.2f}x ({fp16_bytes_512k/1024**3:.2f} GiB -> {kvbits_bytes_512k/1024**3:.2f} GiB) "
        f"cos_sim={cos_sim:.4f} attn_rel_l2={attn_rel:.4f} kl={kl:.5f} "
        f"{'PASS' if (cos_sim > 0.98 and attn_rel < 0.05) else 'FAIL'}"
    )
    if not (cos_sim > 0.98 and attn_rel < 0.05):
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline KVBits cyclic-sector INT4 codec trainer")
    ap.add_argument("--input", type=Path, help="Input .qkvd or .npz file")
    ap.add_argument("--output", type=Path, help="Output .kvbits codec path")
    ap.add_argument("--ridge", type=float, default=1e-2, help="Decoder ridge regularization")
    ap.add_argument("--torch", action="store_true", help="Use PyTorch/ROCm SVD")
    ap.add_argument("--heal-steps", type=int, default=0, help="Stage 2 STE INT4 attention KL healing steps")
    ap.add_argument("--lr", type=float, default=3e-4, help="Healing learning rate")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic cross-layer SVD self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test(use_torch=args.torch)
        return
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is passed")

    if args.input.suffix == ".qkvd":
        kv, q = load_qkvd(args.input)
    else:
        data = np.load(args.input)
        kv = data["kv"]
        q = data["q"] if "q" in data else None

    if kv.shape[0] > 64:
        kv = kv[SINK:]  # exclude attention-sink tokens (kept uncompressed in exact ring)

    n = kv.shape[0]
    n_val = min(2048, max(256, n // 4))
    n_tr = n - n_val
    kv_tr, kv_va = kv[:n_tr], kv[n_tr:]
    q_tr = q_va = None
    if q is not None and q.shape[0] >= 64:
        nq_va = max(32, q.shape[0] // 4)
        q_tr, q_va = q[:-nq_va], q[-nq_va:]

    t0 = time.time()
    codec = fit_kvbits_codec(kv_tr, ridge=args.ridge, use_torch=args.torch)
    c0, e0, kl0 = evaluate_codec(codec, kv_va[: min(1024, n_val)], q_va)
    print(f"Stage 1 SVD+ridge ({time.time()-t0:.1f}s): val cos_sim={c0:.4f} attn_rel_l2={e0:.4f} kl={kl0:.4f}", flush=True)

    if args.heal_steps > 0:
        codec = heal_kvbits_torch(codec, kv_tr, kv_va, q_tr, q_va, steps=args.heal_steps, lr=args.lr)
        c1, e1, kl1 = evaluate_codec(codec, kv_va[: min(1024, n_val)], q_va)
        print(f"Stage 2 STE healed: val cos_sim={c1:.4f} attn_rel_l2={e1:.4f} kl={kl1:.4f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_codec(args.output, codec)
    sz_mb = args.output.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved {args.output} ({sz_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
