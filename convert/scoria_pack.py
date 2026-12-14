"""Reader/writer helpers and encodings for the .scoria pack (see FORMAT.md)."""
import json, mmap, os, re, struct
import numpy as np
import torch

MAGIC = b"SCORIA\x00\x01"
PREFIX = struct.Struct("<8sQQ")  # magic, header length, data start
ALIGN = 256          # every part starts on a 256-byte boundary (relative to data start)
DATA_ALIGN = 4096    # data start


def align(n, a=ALIGN):
    return (n + a - 1) // a * a


# ---------------------------------------------------------------- encodings: sizes (from shape only)

def part_sizes(enc, shape):
    numel = int(np.prod(shape)) if shape else 1
    if enc in ("bf16", "f16"):
        return {"data": numel * 2}
    if enc in ("f32",):
        return {"data": numel * 4}
    if enc == "i64":
        return {"data": numel * 8}
    if enc == "bytes":
        return {"data": numel}
    if enc == "i8row":
        n, k = shape
        return {"codes": n * k, "scales": n * 4}
    if enc == "i8row_t":
        n, k = shape
        np_ = align(n, 16)
        return {"codes": k * np_, "scales": np_ * 4}
    m = re.fullmatch(r"i8g(\d+)(_t)?", enc)
    if m:
        g, tr = int(m.group(1)), bool(m.group(2))
        n, k = shape
        assert k % g == 0
        if tr:
            np_ = align(n, 16)
            return {"codes": k * np_, "scales": (k // g) * np_ * 2}
        return {"codes": n * k, "scales": n * (k // g) * 2}
    if enc == "q4g32":
        *lead, n, k = shape
        rows = int(np.prod(lead)) * n if lead else n
        assert k % 32 == 0
        return {"codes": rows * k // 2, "scales": rows * (k // 32) * 2}
    if enc == "q5g64":
        *lead, n, k = shape
        rows = int(np.prod(lead)) * n if lead else n
        assert k % 64 == 0
        return {"codes": rows * k // 2, "hbits": rows * k // 8, "scales": rows * (k // 64) * 2}
    if enc == "q6g32":
        *lead, n, k = shape
        rows = int(np.prod(lead)) * n if lead else n
        assert k % 32 == 0
        return {"codes": rows * k // 2, "hbits": rows * k // 4, "scales": rows * (k // 32) * 2}
    if enc in ("q4k", "q5k", "q6k"):   # llama.cpp K-quant blocks of 256, repacked (kq_repack)
        *lead, n, k = shape
        rows = int(np.prod(lead)) * n if lead else n
        assert k % 256 == 0
        out = {"codes": rows * k // 2, "hdr": rows * (k // 256) * 16}
        if enc == "q5k":
            out["hbits"] = rows * k // 8
        if enc == "q6k":
            out["hbits"] = rows * k // 4
            out["d"] = rows * (k // 256) * 2
        return out
    if enc in ("iq5k", "iq5ks"):   # ik_llama.cpp IQ5_K / IQ5_KS, repacked (iq_repack)
        *lead, n, k = shape
        rows = int(np.prod(lead)) * n if lead else n
        assert k % 256 == 0
        out = {"codes": rows * k // 2, "hbits": rows * k // 8}
        if enc == "iq5k":
            out["hdr"] = rows * (k // 256) * 16
        else:
            out["hdr"] = rows * k // 32
            out["rd"] = rows * 4
        return out
    if enc == "q8_0":
        r, k = shape
        assert k % 32 == 0
        return {"data": r * (k // 32) * 34}
    raise ValueError(enc)


# ---------------------------------------------------------------- encodings: quantize (torch, fp32 in)

def enc_i8row(w):
    w = w.float()
    s = w.abs().amax(dim=1).clamp_min(1e-30) / 127.0
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    return {"codes": q.contiguous(), "scales": s.float().contiguous()}


def dec_i8row(p, shape):
    n, k = shape
    q = p["codes"].reshape(n, k).float()
    return q * p["scales"][:n, None]


def enc_i8row_t(w):
    n, k = w.shape
    np_ = align(n, 16)
    p = enc_i8row(w)
    codes = torch.zeros(k, np_, dtype=torch.int8)
    codes[:, :n] = p["codes"].T
    scales = torch.zeros(np_, dtype=torch.float32)
    scales[:n] = p["scales"]
    return {"codes": codes.contiguous(), "scales": scales}


def dec_i8row_t(p, shape):
    n, k = shape
    np_ = align(n, 16)
    codes = p["codes"].reshape(k, np_)[:, :n].T.float()
    return codes * p["scales"][:n, None]


def enc_i8g(w, g):
    """int8, f16 scale per group of g along K: w[n,k] = codes[n,k] * scales[n, k//g]"""
    n, k = w.shape
    x = w.float().reshape(n, k // g, g)
    s = (x.abs().amax(-1, keepdim=True) / 127.0).to(torch.float16)
    inv = torch.where(s.float() != 0, 1.0 / s.float(), torch.zeros_like(s, dtype=torch.float32))
    q = torch.round(x * inv).clamp(-127, 127).to(torch.int8).reshape(n, k)
    return {"codes": q.contiguous(), "scales": s.reshape(n, k // g).contiguous()}


def dec_i8g(p, shape, g):
    n, k = shape
    q = p["codes"].reshape(n, k // g, g).float()
    return (q * p["scales"].reshape(n, k // g, 1).float()).reshape(n, k)


def enc_i8g_t(w, g):
    """transposed: codes [K][Np], scales f16 [K/g][Np] (rows padded to Np = multiple of 16 with zeros)"""
    n, k = w.shape
    np_ = align(n, 16)
    p = enc_i8g(w, g)
    codes = torch.zeros(k, np_, dtype=torch.int8)
    codes[:, :n] = p["codes"].T
    scales = torch.zeros(k // g, np_, dtype=torch.float16)
    scales[:, :n] = p["scales"].T
    return {"codes": codes.contiguous(), "scales": scales.contiguous()}


def dec_i8g_t(p, shape, g):
    n, k = shape
    np_ = align(n, 16)
    codes = p["codes"].reshape(k, np_)[:, :n].T.contiguous()
    scales = p["scales"].reshape(k // g, np_)[:, :n].T.contiguous()
    return dec_i8g({"codes": codes, "scales": scales}, shape, g)


def enc_q4g32(w):
    """signed int4 per group of 32 along the last dim; scale = m/-8 with m the signed value of largest |.|
    (as GGUF Q4_0); stored nibble u = q + 8, low nibble first."""
    shp = w.shape
    k = shp[-1]
    g = w.float().reshape(-1, k // 32, 32)
    idx = g.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(g, -1, idx)
    d = (m / -8.0)
    d16 = d.to(torch.float16)
    inv = torch.where(d16.float() != 0, 1.0 / d16.float(), torch.zeros_like(d))
    u = torch.round(g * inv + 8.0).clamp(0, 15).to(torch.uint8)
    u = u.reshape(-1, k)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return {"codes": packed, "scales": d16.reshape(-1, k // 32).contiguous()}


def enc_q5g64(w):
    """signed int5 per group of 64 along the last dim; scale = m/-16 (f16) with m the signed value of largest |.|,
    q = round(x / scale) clamped to [-16, 15] (identical to fq_qbits(w, 5, 64)). Stored u = q + 16: low nibbles
    as in q4g32 ("codes", low nibble first) and the high bits as a bit plane ("hbits": bit j of byte b is element
    8b + j of the row)."""
    shp = w.shape
    k = shp[-1]
    g = w.float().reshape(-1, k // 64, 64)
    idx = g.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(g, -1, idx)
    d16 = (m / -16.0).to(torch.float16)
    df = d16.float()
    inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
    q = torch.round(g * inv).clamp(-16, 15)
    u = (q + 16).to(torch.uint8).reshape(-1, k)
    lo = u & 15
    packed = (lo[:, 0::2] | (lo[:, 1::2] << 4)).contiguous()
    hb = (u >> 4).reshape(-1, k // 8, 8)
    bits = torch.zeros(hb.shape[:-1], dtype=torch.uint8)
    for j in range(8):
        bits |= hb[..., j] << j
    return {"codes": packed, "hbits": bits.reshape(-1, k // 8).contiguous(), "scales": d16.reshape(-1, k // 64).contiguous()}


def dec_q5g64(p, shape):
    k = shape[-1]
    c = p["codes"].reshape(-1, k // 2)
    lo = torch.stack([c & 15, c >> 4], dim=-1).reshape(-1, k)
    b = p["hbits"].reshape(-1, k // 8)
    hi = torch.stack([(b >> j) & 1 for j in range(8)], dim=-1).reshape(-1, k)
    u = (lo | (hi << 4)).float() - 16.0
    s = p["scales"].reshape(-1, k // 64, 1).float()
    return (u.reshape(-1, k // 64, 64) * s).reshape(shape)


def enc_q6g32(w):
    """symmetric int6 per group of 32 along the last dim; q in [-31, 31], scale = max(|x|) / 31 (f16).
    Stored unsigned u = q + 32 in [1, 63]:
      codes: low 4 bits packed 2 per byte (low nibble = even col, high nibble = odd col)
      hbits: top 2 bits packed 4 per byte (bits [2*(j&3) .. 2*(j&3)+1] = (u >> 4) & 3)
      scales: f16 per 32 elements."""
    k = w.shape[-1]
    g = w.float().reshape(-1, k // 32, 32)
    s16 = (g.abs().amax(dim=-1, keepdim=True) / 31.0).to(torch.float16)
    sf = s16.float()
    inv = torch.where(sf != 0, 1.0 / sf, torch.zeros_like(sf))
    q = torch.round(g * inv).clamp(-31, 31)
    u = (q + 32).to(torch.uint8).reshape(-1, k)
    lo = u & 15
    codes = (lo[:, 0::2] | (lo[:, 1::2] << 4)).contiguous()
    hi = (u >> 4).reshape(-1, k // 4, 4)
    hbits = (hi[..., 0] | (hi[..., 1] << 2) | (hi[..., 2] << 4) | (hi[..., 3] << 6)).contiguous()
    return {"codes": codes, "hbits": hbits, "scales": s16.reshape(-1, k // 32).contiguous()}


def dec_q6g32(p, shape):
    k = shape[-1]
    c = p["codes"].reshape(-1, k // 2)
    lo = torch.stack([c & 15, c >> 4], dim=-1).reshape(-1, k)
    hb = p["hbits"].reshape(-1, k // 4)
    hi = torch.stack([(hb >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(-1, k)
    u = (lo | (hi << 4)).float() - 32.0
    s = p["scales"].reshape(-1, k // 32, 1).float()
    return (u.reshape(-1, k // 32, 32) * s).reshape(shape)


def dec_q4g32(p, shape):
    k = shape[-1]
    c = p["codes"].reshape(-1, k // 2)
    u = torch.stack([c & 15, c >> 4], dim=-1).reshape(-1, k // 32, 32).float() - 8.0
    s = p["scales"].reshape(-1, k // 32, 1).float()
    return (u * s).reshape(shape)


def _gptq_quant(w, H, bits, group_size, blocksize=128, damp=0.01):
    """Vectorized GPTQ (Cholesky Hessian error-feedback) symmetric per-group quantizer.
    Returns (u [rows, K] uint8 in [0, 2**bits), scales [rows, K // group_size] float16),
    or None if Cholesky fails even after increased damping."""
    k = w.shape[-1]
    assert k % group_size == 0, f"K={k} not divisible by group_size={group_size}"
    assert H.shape == (k, k), f"H shape {tuple(H.shape)} != ({k}, {k})"
    device = w.device
    W = w.float().reshape(-1, k).clone()
    rows = W.shape[0]
    half = 1 << (bits - 1)

    H64 = H.to(device=device, dtype=torch.float64)
    H64 = 0.5 * (H64 + H64.T)
    if not torch.isfinite(H64).all():
        return None
    diag = torch.diag(H64)
    dead = diag == 0
    if dead.any():
        H64 = H64.clone()
        H64[dead, dead] = 1.0
        diag = torch.diag(H64)
    mean_diag = float(diag.mean().item())
    if not (mean_diag > 0.0) or not np.isfinite(mean_diag):
        return None

    Hinv = None
    diag_idx = torch.arange(k, device=device)
    for mult in (1.0, 10.0, 100.0, 1000.0):
        Hd = H64.clone()
        Hd[diag_idx, diag_idx] += (damp * mult) * mean_diag
        try:
            L = torch.linalg.cholesky(Hd)
            Hinv64 = torch.cholesky_inverse(L)
            cand = torch.linalg.cholesky(Hinv64, upper=True).to(dtype=torch.float32)
            if torch.isfinite(cand).all() and (torch.diag(cand) > 0).all():
                Hinv = cand
                break
        except RuntimeError:
            continue
    if Hinv is None:
        return None

    bs = max(group_size, (int(blocksize) // group_size) * group_size)
    u_all = torch.empty((rows, k), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, k // group_size), dtype=torch.float16, device=device)
    df = None
    inv = None

    for i1 in range(0, k, bs):
        i2 = min(i1 + bs, k)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            if col % group_size == 0:
                gw = W1[:, i:i + group_size]
                idx = gw.abs().argmax(dim=-1, keepdim=True)
                m = torch.gather(gw, -1, idx)
                d16 = (m / -float(half)).to(torch.float16)
                scales[:, col // group_size] = d16.squeeze(-1)
                df = d16.float().squeeze(-1)
                inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))

            w_col = W1[:, i]
            q_int = torch.round(w_col * inv).clamp(-half, half - 1)
            q_val = q_int * df
            u_all[:, col] = (q_int + half).to(torch.uint8)
            err = (w_col - q_val) / Hinv1[i, i]
            Err1[:, i] = err
            if i + 1 < count:
                W1[:, i + 1:] -= err.unsqueeze(1) * Hinv1[i, i + 1:].unsqueeze(0)

        if i2 < k:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return u_all, scales


def enc_q4g32_gptq(w, H, blocksize=128, damp=0.01):
    """GPTQ (Cholesky Hessian error-feedback) quantizer producing the exact q4g32 layout
    ({'codes', 'scales'}) compatible with dec_q4g32 and existing C++/HIP kernels.
    Falls back to RTN enc_q4g32 if Cholesky fails even after increased damping."""
    if w.ndim == 3 and H.ndim == 3:
        parts = [enc_q4g32_gptq(w[e], H[e], blocksize=blocksize, damp=damp) for e in range(w.shape[0])]
        return {k: torch.cat([p[k] for p in parts], dim=0).contiguous() for k in ("codes", "scales")}
    res = _gptq_quant(w, H, bits=4, group_size=32, blocksize=blocksize, damp=damp)
    if res is None:
        return enc_q4g32(w)
    u, scales = res
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return {"codes": packed, "scales": scales.contiguous()}


def enc_q5g64_gptq(w, H, blocksize=128, damp=0.01):
    """GPTQ (Cholesky Hessian error-feedback) quantizer producing the exact q5g64 layout
    ({'codes', 'hbits', 'scales'}) compatible with dec_q5g64 and existing C++/HIP kernels.
    Falls back to RTN enc_q5g64 if Cholesky fails even after increased damping."""
    if w.ndim == 3 and H.ndim == 3:
        parts = [enc_q5g64_gptq(w[e], H[e], blocksize=blocksize, damp=damp) for e in range(w.shape[0])]
        return {k: torch.cat([p[k] for p in parts], dim=0).contiguous() for k in ("codes", "hbits", "scales")}
    res = _gptq_quant(w, H, bits=5, group_size=64, blocksize=blocksize, damp=damp)
    if res is None:
        return enc_q5g64(w)
    u, scales = res
    k = w.shape[-1]
    lo = u & 15
    packed = (lo[:, 0::2] | (lo[:, 1::2] << 4)).contiguous()
    hb = (u >> 4).reshape(-1, k // 8, 8)
    bits = torch.zeros(hb.shape[:-1], dtype=torch.uint8, device=u.device)
    for j in range(8):
        bits |= hb[..., j] << j
    return {"codes": packed, "hbits": bits.reshape(-1, k // 8).contiguous(), "scales": scales.contiguous()}


def _groups(w, g):
    k = w.shape[-1]
    return w.float().reshape(-1, k // g, g)


def enc_q4g32s(w, cands=(0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10)):
    """q4g32 storage, scale chosen per group from m/-8 * f (f in cands) to minimise the squared error.
    Same decode as q4g32."""
    shp = w.shape
    k = shp[-1]
    g = _groups(w, 32)
    idx = g.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(g, -1, idx)
    best_err, best_u, best_d = None, None, None
    for f in cands:
        d16 = (m / -8.0 * f).to(torch.float16)
        df = d16.float()
        inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
        u = torch.round(g * inv + 8.0).clamp(0, 15)
        err = ((u - 8.0) * df - g).pow(2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_u, best_d = err, u, d16
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_u = torch.where(better, u, best_u)
            best_d = torch.where(better, d16, best_d)
    u = best_u.to(torch.uint8).reshape(-1, k)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return {"codes": packed, "scales": best_d.reshape(-1, k // 32).contiguous()}


def enc_q4g32w(w, imp, cands=None):
    """q4g32 storage; per-group scale chosen from m/-8 * f to minimise sum_k imp[k] * err_k^2.
    w [..., N, K], imp broadcastable to w's leading dims with K last: [E, K] for [E, N, K] (expert input stats)."""
    if cands is None:
        cands = [0.70 + 0.025 * i for i in range(21)]  # 0.70 .. 1.20
    shp = w.shape
    k = shp[-1]
    g = w.float().reshape(*shp[:-1], k // 32, 32)
    wt = imp.float().clamp_min(1e-12)
    wt = wt.reshape(*wt.shape[:-1], 1, k // 32, 32) if wt.dim() == len(shp) - 1 else wt.reshape(k // 32, 32)
    idx = g.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(g, -1, idx)
    best_err = best_u = best_d = None
    for f in cands:
        d16 = (m / -8.0 * f).to(torch.float16)
        df = d16.float()
        inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
        u = torch.round(g * inv + 8.0).clamp(0, 15)
        err = (((u - 8.0) * df - g).pow(2) * wt).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_u, best_d = err, u, d16
        else:
            b = err < best_err
            best_err = torch.where(b, err, best_err)
            best_u = torch.where(b, u, best_u)
            best_d = torch.where(b, d16, best_d)
    u = best_u.to(torch.uint8).reshape(-1, k)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return {"codes": packed, "scales": best_d.reshape(-1, k // 32).contiguous()}


def fq_qbits(w, bits, g, asym=False):
    """Fake-quant only (no packed layout yet): symmetric or asymmetric b-bit, f16 scale (and f16 min) per group."""
    x = _groups(w, g)
    if asym:
        lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        d = ((hi - lo) / (2 ** bits - 1)).to(torch.float16).float()
        lo = lo.to(torch.float16).float()
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        q = torch.round((x - lo) * inv).clamp(0, 2 ** bits - 1)
        return (q * d + lo).reshape(w.shape)
    half = 2 ** (bits - 1)
    idx = x.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(x, -1, idx)
    d = (m / -half).to(torch.float16).float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(x * inv).clamp(-half, half - 1)
    return (q * d).reshape(w.shape)


def _wls(x, wt, L):
    """weighted least squares for x ~ d * L + m per group: returns (d, m)"""
    sw, sl, sl2 = wt.sum(-1, keepdim=True), (wt * L).sum(-1, keepdim=True), (wt * L * L).sum(-1, keepdim=True)
    sx, slx = (wt * x).sum(-1, keepdim=True), (wt * L * x).sum(-1, keepdim=True)
    D = sw * sl2 - sl * sl
    ok = D > 1e-30
    Ds = torch.where(ok, D, torch.ones_like(D))
    d = torch.where(ok, (sw * slx - sl * sx) / Ds, torch.zeros_like(D))
    m = torch.where(ok, (sl2 * sx - sl * slx) / Ds, sx / sw.clamp_min(1e-30))
    return d, m


def fq_qbits_w(w, bits, g, imp=None, asym=False, nstep=20, rmin=-1.0, rdelta=0.1, rows=0):
    """Fake-quant with an importance-weighted scale (and min) search per group (llama.cpp make_qkx2-style search,
    our layouts). Storage: b-bit codes, f16 scale (+ f16 min if asym) per group of g along K.
    w [..., N, K]; imp broadcastable to [..., K] (e.g. [E, K] per expert input mean square) or None (uniform).
    Dequant: asym  w = d * L + m, L in [0, 2^b - 1];  sym  w = d * q, q in [-2^(b-1), 2^(b-1) - 1]."""
    shp = w.shape
    k = shp[-1]
    if w.dim() == 3:   # experts: blocks of 16 experts at once (bounded memory, few big ops)
        out = torch.empty(shp, dtype=torch.float32)
        dev = os.environ.get("SCORIA_FQ_DEVICE", "cpu")   # e.g. cuda: run the search on a GPU, 8 experts at a time
        eb = 16 if dev == "cpu" else int(os.environ.get("SCORIA_FQ_BLOCK", "8"))
        for e0 in range(0, shp[0], eb):
            wb = w[e0:e0 + eb].reshape(-1, k).to(dev)
            ib = None if imp is None else imp[e0:e0 + eb].to(dev)
            out[e0:e0 + eb] = fq_qbits_w(wb, bits, g, ib, asym, nstep, rmin, rdelta, rows=shp[1]).reshape(-1, shp[1], k).cpu()
        return out
    x = w.float().reshape(shp[0], k // g, g)
    if imp is None:
        wt = torch.ones_like(x)
    elif rows:   # imp [Eb, K] for x = Eb experts x rows rows
        wt = imp.float().clamp_min(1e-12).reshape(-1, 1, k // g, g).expand(-1, rows, -1, -1).reshape(x.shape)
    else:
        wt = imp.float().clamp_min(1e-12).reshape(1, k // g, g).expand_as(x)
    wt = wt + 1e-8 * wt.mean()
    nmax = 2 ** bits - 1 if asym else 2 ** (bits - 1)
    best_err = best_q = None
    if asym:
        mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        rng = (mx - mn).clamp_min(1e-30)
        for i in range(-1, nstep + 1):
            isc = nmax / rng if i < 0 else (rmin + rdelta * i + nmax) / rng
            L = torch.round((x - mn) * isc).clamp(0, nmax)
            d, m = _wls(x, wt, L)
            if i < 0:
                d, m = rng / nmax, mn
            d16, m16 = d.half().float(), m.half().float()
            q = d16 * L + m16
            err = (wt * (q - x).pow(2)).sum(-1, keepdim=True)
            if best_err is None:
                best_err, best_q = err, q
            else:
                b = err < best_err
                best_err = torch.where(b, err, best_err)
                best_q = torch.where(b, q, best_q)
    else:
        idx = x.abs().argmax(dim=-1, keepdim=True)
        mm = torch.gather(x, -1, idx)
        for i in range(-1, nstep + 1):
            f = 1.0 if i < 0 else 0.7 + 0.025 * i
            d0 = (mm / -nmax * f)
            inv = torch.where(d0 != 0, 1.0 / d0, torch.zeros_like(d0))
            qi = torch.round(x * inv).clamp(-nmax, nmax - 1)
            # refit d for these codes (weighted LS through the origin), keep the better of the two
            num, den = (wt * qi * x).sum(-1, keepdim=True), (wt * qi * qi).sum(-1, keepdim=True)
            d1 = torch.where(den > 0, num / den.clamp_min(1e-30), d0)
            for d in (d0, d1):
                d16 = d.half().float()
                q = d16 * qi
                err = (wt * (q - x).pow(2)).sum(-1, keepdim=True)
                if best_err is None:
                    best_err, best_q = err, q
                else:
                    b = err < best_err
                    best_err = torch.where(b, err, best_err)
                    best_q = torch.where(b, q, best_q)
    return best_q.reshape(shp)


def enc_q8_0(w):
    r, k = w.shape
    g = w.float().reshape(r, k // 32, 32)
    d = (g.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16)
    inv = torch.where(d.float() != 0, 1.0 / d.float(), torch.zeros_like(d, dtype=torch.float32))
    q = torch.round(g * inv).clamp(-127, 127).to(torch.int8)
    blk = torch.cat([d.view(torch.uint8).reshape(r, k // 32, 2), q.view(torch.uint8)], dim=-1)
    return {"data": blk.reshape(-1).contiguous()}


def dec_q8_0(p, shape):
    r, k = shape
    b = p["data"].reshape(r, k // 32, 34)
    d = b[..., :2].contiguous().view(torch.float16).float()
    q = b[..., 2:].contiguous().view(torch.int8).float()
    return (q * d).reshape(r, k)


def enc_raw(w, enc):
    dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "i64": torch.int64,
          "bytes": torch.uint8}[enc]
    return {"data": w.to(dt).contiguous()}


ENCODERS = {"i8row": enc_i8row, "i8row_t": enc_i8row_t, "q4g32": enc_q4g32, "q5g64": enc_q5g64, "q6g32": enc_q6g32, "q8_0": enc_q8_0}
DECODERS = {"i8row": dec_i8row, "i8row_t": dec_i8row_t, "q4g32": dec_q4g32, "q5g64": dec_q5g64, "q6g32": dec_q6g32, "q8_0": dec_q8_0}


def _i8g(enc):
    m = re.fullmatch(r"i8g(\d+)(_t)?", enc)
    return (int(m.group(1)), bool(m.group(2))) if m else None


def encode(w, enc):
    if (gt := _i8g(enc)):
        return (enc_i8g_t if gt[1] else enc_i8g)(w, gt[0])
    return ENCODERS[enc](w) if enc in ENCODERS else enc_raw(w, enc)


def decode(p, enc, shape):
    if (gt := _i8g(enc)):
        return (dec_i8g_t if gt[1] else dec_i8g)(p, shape, gt[0])
    return DECODERS[enc](p, shape)


def is_quant(enc):
    return enc in DECODERS or _i8g(enc) is not None


def as_bytes(t):
    return t.contiguous().view(torch.uint8).numpy() if t.dtype != torch.uint8 else t.contiguous().numpy()


# ---------------------------------------------------------------- llama.cpp K-quant blocks, repacked for the GPU
#
# A row of K weights is K/256 superblocks. Every 32-element chunk g of a row decodes as
#   q4k / q5k: w = d * sc[j] * u - dmin * m[j], j = g % 8, u in [0, 16) / [0, 32)
#   q6k:       w = d * sc[2j + (e >= 16)] * (u - 32), u in [0, 64)
# Parts (per row): "codes" K/2 bytes, the low 4 bits of u in q4g32's nibble order (byte b = elements 2b, 2b+1);
# "hdr" 16 bytes per superblock: q4k/q5k the GGUF block's own first 16 bytes (f16 d, f16 dmin, 12 bytes of packed
# 6-bit sc / m), q6k its 16 int8 scales; "hbits" q5k bit 4 of u as in q5g64 (bit e of u32 word g = element 32g+e),
# q6k two such u32 planes per chunk (word 2g: bit 4, word 2g+1: bit 5); "d" q6k: f16 d per superblock.
# Bytes per weight are the GGUF's: 4.5 / 5.5 / 6.5625 bits.

KQ_BLOCK = {"q4k": 144, "q5k": 176, "q6k": 210}


def _bitplane(bit):
    """[rows, K] 0/1 -> [rows, K/8] bytes, bit j of byte b = element 8b + j"""
    b = bit.reshape(bit.shape[0], -1, 8).astype(np.uint8)
    return (b << np.arange(8, dtype=np.uint8)).sum(-1, dtype=np.uint8)


def kq_unpack(raw, enc):
    """GGUF blocks [rows, nb * block] (uint8) -> u [rows, nb*256] uint8, hdr [rows, nb, 16], d [rows, nb] f16 | None"""
    rows = raw.shape[0]
    bl = raw.reshape(rows, -1, KQ_BLOCK[enc])
    nb = bl.shape[1]
    if enc in ("q4k", "q5k"):
        hdr = bl[..., :16]
        qs = bl[..., -128:].reshape(rows, nb, 4, 1, 32)
        u = np.concatenate([qs & 15, qs >> 4], axis=3).reshape(rows, nb, 256)
        if enc == "q5k":
            qh = bl[..., 16:48].reshape(rows, nb, 1, 32)
            u = u | (((qh >> np.arange(8, dtype=np.uint8).reshape(8, 1)) & 1) << 4).reshape(rows, nb, 256)
        return u.reshape(rows, nb * 256), np.ascontiguousarray(hdr), None
    ql = bl[..., :128].reshape(rows, nb, 2, 1, 64)
    ql = np.concatenate([ql & 15, ql >> 4], axis=3).reshape(rows, nb, 2, 128)
    qh = bl[..., 128:192].reshape(rows, nb, 2, 1, 32)
    qh = ((qh >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(4, 1)) & 3).reshape(rows, nb, 2, 128)
    u = (ql | (qh << 4)).reshape(rows, nb * 256)
    return u, np.ascontiguousarray(bl[..., 192:208]), np.ascontiguousarray(bl[..., 208:210]).view(np.float16)[..., 0]


def kq_repack(raw, enc):
    u, hdr, d = kq_unpack(raw, enc)
    rows, k = u.shape
    lo = u & 15
    p = {"codes": np.ascontiguousarray(lo[:, 0::2] | (lo[:, 1::2] << 4)), "hdr": hdr.reshape(rows, -1)}
    if enc == "q5k":
        p["hbits"] = _bitplane((u >> 4) & 1)
    if enc == "q6k":
        b4 = _bitplane((u >> 4) & 1).reshape(rows, k // 32, 1, 4)
        b5 = _bitplane((u >> 5) & 1).reshape(rows, k // 32, 1, 4)
        p["hbits"] = np.concatenate([b4, b5], axis=2).reshape(rows, -1)
        p["d"] = np.ascontiguousarray(d)
    return p


def dec_kq(p, enc, k):
    """repacked parts -> float32 [rows, k] (inverse of kq_repack, for verification)"""
    c = p["codes"]
    rows = c.shape[0]
    u = np.stack([c & 15, c >> 4], axis=-1).reshape(rows, k).astype(np.int32)
    unbits = lambda b: ((b.reshape(rows, -1, 1) >> np.arange(8, dtype=np.uint8)) & 1).reshape(rows, -1).astype(np.int32)
    nb = k // 256
    if enc == "q6k":
        hb = p["hbits"].reshape(rows, k // 32, 2, 4)
        u |= unbits(hb[:, :, 0].copy()) << 4
        u |= unbits(hb[:, :, 1].copy()) << 5
        sc = p["hdr"].reshape(rows, nb, 16).view(np.int8).astype(np.float32)
        d = p["d"].reshape(rows, nb).astype(np.float32)
        return ((u - 32).reshape(rows, nb, 16, 16) * (d[..., None] * sc)[..., None]).reshape(rows, k)
    if enc == "q5k":
        u |= unbits(p["hbits"]) << 4
    h = p["hdr"].reshape(rows, nb, 16)
    d = h[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    dmin = h[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    q = h[..., 4:16].astype(np.int32)
    sc = np.concatenate([q[..., 0:4] & 63, (q[..., 8:12] & 15) | ((q[..., 0:4] >> 6) << 4)], axis=-1)
    m = np.concatenate([q[..., 4:8] & 63, (q[..., 8:12] >> 4) | ((q[..., 4:8] >> 6) << 4)], axis=-1)
    w = u.reshape(rows, nb, 8, 32) * (d[..., None] * sc)[..., None] - (dmin[..., None] * m)[..., None]
    return w.reshape(rows, k).astype(np.float32)


# ---------------------------------------------------------------- ik_llama.cpp IQ5_K / IQ5_KS, repacked for the GPU
#
# Both map a 5-bit index u to a non-linear int8 grid IQ5NL[u + 32 e] (the e = 1 half is the e = 0 half + 2):
#   iq5k:  per 16-weight sub-block s of a superblock, w = d * (sc6[s] - 32) * IQ5NL[u + 32 e[s]]
#          (header = the block's first 16 bytes: f16 d, u16 extra (e bit s), scales_h[4], scales_l[8])
#   iq5ks: per 32-weight chunk c, w = rd * ((b[c] & 254) - 127) * IQ5NL[u + 32 (b[c] & 1)]
#          ("hdr" = the scale byte b per chunk, "rd" = the row's f32 scale)
# "codes" and "hbits" as the K-quants (low 4 bits of u in q4g32 nibble order; bit 4 as a q5g64 bit plane).
# Bytes per weight are ik's: 5.5 / 5.25 + 32 / K bits.

IQ5NL = np.array([-126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
                  -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121], dtype=np.int32)
IQ5NL = np.concatenate([IQ5NL, IQ5NL + 2])


def _iq5_idx(qs, qh):
    """qs [rows, nb, 128], qh [rows, nb, 32] -> u [rows, nb, 256]; element 64i + m (m < 32): qs[32i + m] & 15,
    bit 2i of qh[m]; 64i + 32 + m: qs[32i + m] >> 4, bit 2i + 1"""
    rows, nb = qs.shape[:2]
    q = qs.reshape(rows, nb, 4, 1, 32)
    lo = np.concatenate([q & 15, q >> 4], axis=3)                      # [rows, nb, 4 i, 2 half, 32 m]
    sh = (2 * np.arange(4).reshape(4, 1) + np.arange(2).reshape(1, 2)).astype(np.uint8)
    hb = (qh.reshape(rows, nb, 1, 1, 32) >> sh.reshape(4, 2, 1)) & 1
    return (lo | (hb << 4)).reshape(rows, nb, 256)


def iq_unpack(raw, enc, k):
    """ik rows [rows, row_size] -> u [rows, k], header parts"""
    rows, nb = raw.shape[0], k // 256
    if enc == "iq5k":
        bl = raw.reshape(rows, nb, 176)
        return _iq5_idx(bl[..., 16:144], bl[..., 144:176]).reshape(rows, k), {"hdr": bl[..., :16].reshape(rows, -1)}
    rd = np.ascontiguousarray(raw[:, :4]).view(np.float32)
    bl = raw[:, 4:].reshape(rows, nb, 168)
    return (_iq5_idx(bl[..., 8:136], bl[..., 136:168]).reshape(rows, k),
            {"hdr": np.ascontiguousarray(bl[..., :8]).reshape(rows, -1), "rd": np.ascontiguousarray(rd)})


def iq_repack(raw, enc, k):
    u, p = iq_unpack(raw, enc, k)
    lo = u & 15
    p["codes"] = np.ascontiguousarray(lo[:, 0::2] | (lo[:, 1::2] << 4))
    p["hbits"] = _bitplane((u >> 4) & 1)
    return p


def dec_iq(p, enc, k):
    """repacked parts -> float32 [rows, k] (inverse of iq_repack, for verification)"""
    c = p["codes"]
    rows = c.shape[0]
    u = np.stack([c & 15, c >> 4], axis=-1).reshape(rows, k).astype(np.int32)
    u |= ((p["hbits"].reshape(rows, -1, 1) >> np.arange(8, dtype=np.uint8)) & 1).reshape(rows, k).astype(np.int32) << 4
    if enc == "iq5ks":
        b = p["hdr"].reshape(rows, k // 32).astype(np.int32)
        dl = p["rd"].reshape(rows, 1).astype(np.float32) * ((b & 254) - 127).astype(np.float32)
        v = IQ5NL[u.reshape(rows, k // 32, 32) + 32 * (b & 1)[..., None]]
        return (v * dl[..., None]).reshape(rows, k).astype(np.float32)
    h = p["hdr"].reshape(rows, k // 256, 16)
    d = h[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    extra = h[..., 2:4].copy().view(np.uint16)[..., 0].astype(np.int32)
    s = np.arange(16)
    sl = (h[..., 8 + (s >> 1)].astype(np.int32) >> (4 * (s & 1))) & 15
    shi = (h[..., 4 + (s >> 2)].astype(np.int32) >> (2 * (s & 3))) & 3
    dl = d[..., None] * ((sl | (shi << 4)) - 32).astype(np.float32)          # [rows, nb, 16]
    e = (extra[..., None] >> s) & 1
    v = IQ5NL[u.reshape(rows, k // 256, 16, 16) + 32 * e[..., None]]
    return (v * dl[..., None]).reshape(rows, k).astype(np.float32)


# ---------------------------------------------------------------- reader

class Pack:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, hlen, self.data_start = PREFIX.unpack_from(self.mm, 0)
        if magic != MAGIC:
            raise ValueError("not a .scoria pack")
        self.header = json.loads(bytes(self.mm[PREFIX.size:PREFIX.size + hlen]))
        self.tensors = {t["name"]: t for t in self.header["tensors"]}

    def part(self, name, part, dtype):
        off, n = self.tensors[name]["parts"][part]
        a = np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=self.data_start + off)
        return torch.from_numpy(a.copy()).view(dtype)

    def parts(self, name):
        t = self.tensors[name]
        enc = t["enc"]
        if _i8g(enc):
            dts = {"codes": torch.int8, "scales": torch.float16}
            return {p: self.part(name, p, dt) for p, dt in dts.items()}
        dts = {"i8row": {"codes": torch.int8, "scales": torch.float32},
               "i8row_t": {"codes": torch.int8, "scales": torch.float32},
               "q4g32": {"codes": torch.uint8, "scales": torch.float16},
               "q5g64": {"codes": torch.uint8, "hbits": torch.uint8, "scales": torch.float16},
               "q6g32": {"codes": torch.uint8, "hbits": torch.uint8, "scales": torch.float16},
               "q4k": {"codes": torch.uint8, "hdr": torch.uint8},
               "q5k": {"codes": torch.uint8, "hdr": torch.uint8, "hbits": torch.uint8},
               "q6k": {"codes": torch.uint8, "hdr": torch.uint8, "hbits": torch.uint8, "d": torch.float16},
               "iq5k": {"codes": torch.uint8, "hdr": torch.uint8, "hbits": torch.uint8},
               "iq5ks": {"codes": torch.uint8, "hdr": torch.uint8, "hbits": torch.uint8, "rd": torch.float32},
               "q8_0": {"data": torch.uint8},
               "bf16": {"data": torch.bfloat16}, "f16": {"data": torch.float16}, "f32": {"data": torch.float32},
               "i64": {"data": torch.int64}, "bytes": {"data": torch.uint8}}[enc]
        return {p: self.part(name, p, dt) for p, dt in dts.items()}

    def dequant(self, name):
        t = self.tensors[name]
        p = self.parts(name)
        if is_quant(t["enc"]):
            return decode(p, t["enc"], t["shape"])
        if "data" not in p:   # block formats decoded by llama.cpp / ik_llama.cpp only (q4k..q6k, iq5ks, iq5k)
            raise NotImplementedError(f"{name}: no Python decoder for {t['enc']}")
        return p["data"].reshape(t["shape"])
