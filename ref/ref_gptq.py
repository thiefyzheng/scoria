#!/usr/bin/env python3
"""GPTQ rounding for the routed experts, in the q5g64 format (scoria_pack.enc_q5g64 layout, kernels unchanged).

Runs the BF16 model layer by layer over a calibration text (as ref_imatrix.py) and, for every routed expert, accumulates
the Hessian of its output error: H = sum over routed tokens of (r x)(r x)^T, with r the token's routing weight (the
expert's output is scaled by r, so that is the error that reaches the residual stream). Gate|up uses the expert input
[2048 x 2048], down uses the activated intermediate [512 x 512]. Rare experts see few tokens, so each expert's Hessian is
shrunk toward the layer's pooled per-token Hessian (--prior pseudo-tokens). Then GPTQ, batched over experts on the
device, with q5g64's own scale rule (signed absmax / -16 per group of 64, f16) taken from the error-updated weights at
the start of each group.

Writes OUT/L{layer}.pt = {"gate_up": {"u": uint8 [E, 1024, 2048], "s": f16 [E, 1024, 32]},
                           "down": {"u": uint8 [E, 2048, 512], "s": f16 [E, 2048, 8]}, "n": [E], "obj": {...}}
with u = q + 16 (q in [-16, 15]); w = q * s. ref_kld.py reads them as experts=q5g64g (SCORIA_GPTQ=OUT).

usage: ref_gptq.py --text data/calibration_codechat_v1.txt --chunks 400 --ctx 512 --device cuda --batch 24 \
                   --layers 0-7 --out refout/gptq-q5g64-cc1
"""
import argparse, json, os, sys, time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import Ckpt, LazyNgram, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

WS = os.environ.get("SCORIA_WORKSPACE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STATS = {}
WEIGHT1 = False


def experts_forward_with_hessian(self, hidden_states, top_k_index, top_k_weights):
    st = STATS
    E = self.num_experts
    if "Hg" not in st:
        dv = hidden_states.device
        st["Hg"] = torch.zeros(E, self.hidden_dim, self.hidden_dim, dtype=torch.float32, device=dv)
        st["Hd"] = torch.zeros(E, self.intermediate_dim, self.intermediate_dim, dtype=torch.float32, device=dv)
        st["n"] = torch.zeros(E, dtype=torch.int64, device=dv)
        if WEIGHT1:   # also the linear-in-r Hessians (MoEQuant's weighting)
            st["Hg1"] = torch.zeros_like(st["Hg"])
            st["Hd1"] = torch.zeros_like(st["Hd"])
    final = torch.zeros_like(hidden_states)
    mask = torch.nn.functional.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = e[0]
        if e == E:
            continue
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        r = top_k_weights[tok, pos, None].float()
        gate, up = nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        xr, hr = x.float() * r, h.float() * r
        st["Hg"][e].addmm_(xr.T, xr)
        st["Hd"][e].addmm_(hr.T, hr)
        st["n"][e] += x.shape[0]
        if WEIGHT1:
            x1, h1 = x.float() * r.sqrt(), h.float() * r.sqrt()
            st["Hg1"][e].addmm_(x1.T, x1)
            st["Hd1"][e].addmm_(h1.T, h1)
        y = nn.functional.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final


def shrink(H, n, prior):
    """H [E, K, K] sums over each expert's tokens -> H_e + prior * (pooled per-token H); returns per-token scale"""
    tot = n.sum().clamp_min(1).double()
    pooled = (H.double().sum(0) / tot).float()
    return H + prior * pooled


def q5g64_scale(gw):
    """q5g64's scale rule on a group [..., 64]: signed absmax / -16, rounded to f16"""
    idx = gw.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(gw, -1, idx)
    d16 = (m / -16.0).to(torch.float16)
    df = d16.float()
    return d16, df, torch.where(df != 0, 1.0 / df, torch.zeros_like(df))


def hinv_upper(H, damp):
    """upper Cholesky factor of H^-1 (GPTQ), batched; per-expert damping raised where Cholesky fails"""
    E, K, _ = H.shape
    dev = H.device
    H = H.double().cpu()   # ROCm's float64 TRSM/cholesky_inverse stalls for minutes; CPU LAPACK takes seconds
    H = 0.5 * (H + H.transpose(1, 2))
    d = torch.diagonal(H, dim1=1, dim2=2)
    dead = d <= 0
    if dead.any():
        H = H.clone()
        torch.diagonal(H, dim1=1, dim2=2)[dead] = 1.0
        d = torch.diagonal(H, dim1=1, dim2=2)
    mean_d = d.mean(-1)
    out = torch.empty(E, K, K, dtype=torch.float32)
    todo = torch.arange(E)
    mult = 1.0
    eye = torch.eye(K, dtype=torch.float64)
    while len(todo):
        Hd = H[todo] + (damp * mult * mean_d[todo])[:, None, None] * eye
        L, info = torch.linalg.cholesky_ex(Hd)
        ok = info == 0
        if ok.any():
            Hi = torch.cholesky_inverse(L[ok])
            U, info2 = torch.linalg.cholesky_ex(Hi, upper=True)
            ok2 = info2 == 0
            idx = todo[ok][ok2]
            out[idx] = U[ok2].float()
            bad = torch.cat([todo[~ok], todo[ok][~ok2]])
        else:
            bad = todo
        todo = bad
        mult *= 10.0
        if mult > 1e4 and len(todo):
            raise RuntimeError(f"Cholesky failed for experts {todo.tolist()}")
    return out.to(dev)


def search_scale(gw, wt, cands):
    """q5g64 scale per group with a weighted-MSE search: d = (m / -16) * f for f in cands, keep the best.
    gw [E, R, 64] group weights, wt [E, 1, 64] column weights -> d16, df, inv as q5g64_scale"""
    idx = gw.abs().argmax(dim=-1, keepdim=True)
    m = torch.gather(gw, -1, idx)
    best, bd = None, None
    for f in cands:
        d = ((m / -16.0) * f).to(torch.float16).float()
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        err = ((gw - torch.round(gw * inv).clamp(-16, 15) * d) ** 2 * wt).sum(-1, keepdim=True)
        if best is None:
            best, bd = err, d
        else:
            better = err < best
            best = torch.where(better, err, best)
            bd = torch.where(better, d, bd)
    return bd.to(torch.float16), bd, torch.where(bd != 0, 1.0 / bd, torch.zeros_like(bd))


SCALE_CANDS = None   # e.g. (0.80, 0.85, ..., 1.05): weighted-MSE scale search at each group start


def gptq_q5g64(W, Hinv, bs=128):
    """W [E, R, K] fp32 (modified in place), Hinv [E, K, K] upper -> u uint8 [E, R, K], s f16 [E, R, K/64]"""
    E, R, K = W.shape
    G = 64
    u = torch.empty(E, R, K, dtype=torch.uint8, device=W.device)
    s = torch.empty(E, R, K // G, dtype=torch.float16, device=W.device)
    for i1 in range(0, K, bs):
        i2 = min(i1 + bs, K)
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hi1 = Hinv[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % G == 0 and SCALE_CANDS:
                dg = torch.diagonal(Hinv, dim1=1, dim2=2)[:, col:col + G]
                d16, df, inv = search_scale(W1[:, :, i:i + G], (1.0 / dg ** 2)[:, None, :], SCALE_CANDS)
                s[:, :, col // G] = d16[..., 0]
                df, inv = df[..., 0], inv[..., 0]
            elif col % G == 0:
                d16, df, inv = q5g64_scale(W1[:, :, i:i + G])
                s[:, :, col // G] = d16[..., 0]
                df, inv = df[..., 0], inv[..., 0]
            w = W1[:, :, i]
            q = torch.round(w * inv).clamp(-16, 15)
            u[:, :, col] = (q + 16).to(torch.uint8)
            err = (w - q * df) / Hi1[:, i, i][:, None]
            Err1[:, :, i] = err
            if i + 1 < i2 - i1:
                W1[:, :, i + 1:] -= err[:, :, None] * Hi1[:, i, i + 1:][:, None, :]
        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])
    return u, s


# ---- GPTQ inside llama.cpp's Q5_K grid (blocks of 256: f16 d, dmin; 8 sub-blocks of 32 with 6-bit scale and min) ----
# Each super-block's d/dmin/scales come from llama.cpp's own quantizer (imatrix-weighted search) run on the
# error-updated weights at the start of that super-block; GPTQ then picks the 5-bit codes with error feedback.
# Output is the exact block_q5_K bytes, so the engine's Q5_K kernels and the GGUF dequantizer read it unchanged.

def _q5k_hdr_parse(hdr):
    """hdr uint8 [..., 16] (d, dmin as f16, scales[12]) -> D [..., 8], M [..., 8] float32 (y = D * q - M)"""
    h = hdr.to(torch.int32)
    d = hdr[..., 0:2].contiguous().view(torch.float16).float()[..., 0]
    dmin = hdr[..., 2:4].contiguous().view(torch.float16).float()[..., 0]
    q = h[..., 4:16]
    sc, mn = [], []
    for j in range(8):
        if j < 4:
            sc.append(q[..., j] & 63); mn.append(q[..., j + 4] & 63)
        else:
            sc.append((q[..., j + 4] & 0xF) | ((q[..., j - 4] >> 6) << 4))
            mn.append((q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4))
    sc = torch.stack(sc, -1).float(); mn = torch.stack(mn, -1).float()
    return d[..., None] * sc, dmin[..., None] * mn


KQ = {"Q4_K": (144, 15), "Q5_K": (176, 31)}   # block bytes, max code


def _kq_pack(hdr, q, fmt):
    """hdr uint8 [N, 16], codes q uint8 [N, 256] -> block bytes uint8 [N, 144 | 176] (Q4_K | Q5_K)"""
    N = q.shape[0]
    q = q.to(torch.int32).reshape(N, 4, 2, 32)            # [g, half, l]: element 64g + 32*half + l
    qs = ((q[:, :, 0] & 15) | ((q[:, :, 1] & 15) << 4)).reshape(N, 128)
    if fmt == "Q4_K":
        return torch.cat([hdr, qs.to(torch.uint8)], 1)
    qh = torch.zeros(N, 32, dtype=torch.int32)
    for g in range(4):
        qh |= (q[:, g, 0] >> 4) << (2 * g)
        qh |= (q[:, g, 1] >> 4) << (2 * g + 1)
    return torch.cat([hdr, qh.to(torch.uint8), qs.to(torch.uint8)], 1)


def kq_headers(Wc, imp, fmt, threads=8):
    """llama.cpp Q4_K / Q5_K of Wc [E, R, 256] (imatrix imp [E, 256]) -> hdr uint8 [E, R, 16]"""
    import ggml_q
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    ggml_q.lib()
    x = Wc.float().cpu().numpy()
    im = imp.float().cpu().numpy()
    def one(e):
        b = ggml_q._quant(fmt, np.ascontiguousarray(x[e]), np.ascontiguousarray(im[e]))
        return b.reshape(x.shape[1], KQ[fmt][0])[:, :16]
    with ThreadPoolExecutor(threads) as ex:
        hs = list(ex.map(one, range(x.shape[0])))
    return torch.from_numpy(np.stack(hs))


def gptq_kq(W, Hinv, imp, fmt="Q5_K", threads=8):
    """W [E, R, K] fp32 (modified in place), Hinv [E, K, K] upper, imp [E, K] (imatrix for the scale search)
    -> Q4_K / Q5_K block bytes uint8 [E, R, K/256, 144 | 176] on the CPU"""
    E, R, K = W.shape
    B = 256
    nbytes, qmax = KQ[fmt]
    out = torch.empty(E, R, K // B, nbytes, dtype=torch.uint8)
    for i1 in range(0, K, B):
        i2 = i1 + B
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hi1 = Hinv[:, i1:i2, i1:i2]
        hdr = kq_headers(W1, imp[:, i1:i2], fmt, threads)   # [E, R, 16] from the error-updated weights
        D, M = _q5k_hdr_parse(hdr)
        D, M = D.to(W.device), M.to(W.device)                 # [E, R, 8]
        Dinv = torch.where(D != 0, 1.0 / D, torch.zeros_like(D))
        codes = torch.empty(E, R, B, dtype=torch.uint8, device=W.device)
        for i in range(B):
            j = i // 32
            w = W1[:, :, i]
            q = torch.round((w + M[:, :, j]) * Dinv[:, :, j]).clamp(0, qmax)
            codes[:, :, i] = q.to(torch.uint8)
            err = (w - (q * D[:, :, j] - M[:, :, j])) / Hi1[:, i, i][:, None]
            Err1[:, :, i] = err
            if i + 1 < B:
                W1[:, :, i + 1:] -= err[:, :, None] * Hi1[:, i, i + 1:][:, None, :]
        out[:, :, i1 // B] = _kq_pack(hdr.reshape(-1, 16), codes.cpu().reshape(-1, B), fmt).reshape(E, R, nbytes)
        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])
    return out


def gptq_kq_actorder(W, H, imp, fmt="Q5_K", damp=0.1, threads=8):
    """act-order GPTQ in a K-quant grid with static scales: d/dmin/scales of every super-block from llama.cpp on the
    ORIGINAL weights, then columns quantized in descending diag(H) order. W [E, R, K], H [E, K, K] (shrunk)."""
    E, R, K = W.shape
    B = 256
    nbytes, qmax = KQ[fmt]
    hdr = torch.stack([kq_headers(W[:, :, i:i + B], imp[:, i:i + B], fmt, threads) for i in range(0, K, B)], 2)
    D, M = _q5k_hdr_parse(hdr)                         # [E, R, nb, 8]
    D = D.reshape(E, R, -1).repeat_interleave(32, -1).to(W.device)   # per column [E, R, K]
    M = M.reshape(E, R, -1).repeat_interleave(32, -1).to(W.device)
    Dinv = torch.where(D != 0, 1.0 / D, torch.zeros_like(D))
    codes = torch.empty(E, R, K, dtype=torch.uint8, device=W.device)
    for e in range(E):
        perm = torch.argsort(torch.diagonal(H[e]), descending=True)
        Hp = H[e][perm][:, perm]
        Hi = hinv_upper(Hp[None], damp)[0]
        Wp = W[e][:, perm].clone()
        Dp, Mp, Dip = D[e][:, perm], M[e][:, perm], Dinv[e][:, perm]
        for i1 in range(0, K, 128):
            i2 = min(i1 + 128, K)
            W1 = Wp[:, i1:i2].clone(); Err1 = torch.zeros_like(W1); Hi1 = Hi[i1:i2, i1:i2]
            for i in range(i2 - i1):
                c = i1 + i
                w = W1[:, i]
                q = torch.round((w + Mp[:, c]) * Dip[:, c]).clamp(0, qmax)
                codes[e, :, perm[c]] = q.to(torch.uint8)
                err = (w - (q * Dp[:, c] - Mp[:, c])) / Hi1[i, i]
                Err1[:, i] = err
                W1[:, i + 1:] -= err[:, None] * Hi1[i, i + 1:][None, :]
            Wp[:, i2:] -= Err1 @ Hi[i1:i2, i2:]
    out = torch.empty(E, R, K // B, nbytes, dtype=torch.uint8)
    for b in range(K // B):
        out[:, :, b] = _kq_pack(hdr[:, :, b].reshape(-1, 16), codes[:, :, b * B:(b + 1) * B].cpu().reshape(-1, B),
                                fmt).reshape(E, R, nbytes)
    return out


def deq_kq(blocks):
    """uint8 [E, R, nb, 144 | 176] -> float32 [E, R, nb * 256] (llama.cpp's dequantizer)"""
    import ggml_q
    E, R, nb, nbytes = blocks.shape
    fmt = {144: "Q4_K", 176: "Q5_K"}[nbytes]
    y = ggml_q._deq(fmt, blocks.contiguous().numpy().reshape(-1), E * R, nb * 256)
    return torch.from_numpy(y).reshape(E, R, nb * 256)


def deq(u, s):
    E, R, K = u.shape
    return ((u.float() - 16.0).reshape(E, R, K // 64, 64) * s.float()[..., None]).reshape(E, R, K)


def rtn(W):
    E, R, K = W.shape
    g = W.reshape(E, R, K // 64, 64)
    _, df, inv = q5g64_scale(g)
    return (torch.round(g * inv).clamp(-16, 15) * df).reshape(E, R, K)


def objective(W, Q, H):
    """sum_e tr((W - Q) H (W - Q)^T): the calibration-weighted output error"""
    D = (W - Q)
    return torch.einsum("erk,ekl,erl->e", D, H, D)


def hadamard(K, seed):
    """orthonormal random-sign Hadamard, identical to ref_kld.hadamard (the R<enc> specs undo it)"""
    Hm = torch.ones(1, 1, dtype=torch.float64)
    while Hm.shape[0] < K:
        Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    sg = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).double()
    return (Hm * sg[None, :] / K ** 0.5).float()


def quantize(W0, H, n, prior, damp, eb, dev, R=None):
    """W0 [E, R, K] (CPU, any dtype) -> u, s on the CPU; also the objective for GPTQ vs plain rounding.
    R: optional [K, K] rotation of the input dim (quantize W R^T against R H R^T; the codes stay in that basis)"""
    E = W0.shape[0]
    if R is not None:
        Rd = R.to(H.device)
        H = torch.stack([Rd @ H[e] @ Rd.T for e in range(E)])
        W0 = torch.stack([W0[e].float() @ R.T for e in range(E)])
    Hs = shrink(H, n.to(H.device), prior)
    us, ss, og, orr = [], [], [], []
    for e0 in range(0, E, eb):
        W = W0[e0:e0 + eb].to(dev).float()
        Hb = Hs[e0:e0 + eb]
        Hi = hinv_upper(Hb, damp)
        u, s = gptq_q5g64(W.clone(), Hi)
        Hraw = H[e0:e0 + eb]
        og.append(objective(W, deq(u, s), Hraw).cpu())
        orr.append(objective(W, rtn(W), Hraw).cpu())
        us.append(u.cpu()); ss.append(s.cpu())
        del W, Hi
    return torch.cat(us), torch.cat(ss), torch.cat(og), torch.cat(orr)


def quantize_kq(W0, H, n, prior, damp, eb, dev, parts):
    """K-quant GPTQ. W0 [E, Rows, K]; parts: list of (name, row0, row1, fmt) sharing the Hessian H.
    -> {name: blocks uint8 [E, rows, K/256, nbytes]}, {name: (gptq_obj, plain_obj)} with plain = llama.cpp alone"""
    import ggml_q
    import numpy as np
    E, Rows, K = W0.shape
    Hs = shrink(H, n.to(H.device), prior)
    nn_ = n.to(H.device).clamp_min(1)[:, None].float()
    out = {p[0]: [] for p in parts}
    objs = {p[0]: ([], []) for p in parts}
    seen_all = (n > 0).to(H.device)   # unseen experts: mean importance of the seen experts of the whole layer
    imp_fb = ((torch.diagonal(H[seen_all], dim1=1, dim2=2) / nn_[seen_all]).mean(0, keepdim=True)
              if seen_all.any() else torch.ones(1, K, device=H.device))
    for e0 in range(0, E, eb):
        Hb = H[e0:e0 + eb]
        imp = torch.diagonal(Hb, dim1=1, dim2=2) / nn_[e0:e0 + eb]
        seen = (n[e0:e0 + eb] > 0).to(H.device)[:, None]
        imp = torch.where(seen, imp, imp_fb).clamp_min(1e-12)
        Hi = hinv_upper(Hs[e0:e0 + eb], damp)
        Wb = W0[e0:e0 + eb].to(dev).float()
        for name, r0, r1, fmt in parts:
            blk = gptq_kq(Wb[:, r0:r1].clone(), Hi, imp, fmt)
            out[name].append(blk)
            Wp = Wb[:, r0:r1]
            q_g = deq_kq(blk).to(dev)
            x = Wp.cpu().numpy(); im = imp.cpu().numpy()
            pl = torch.from_numpy(np.stack([ggml_q._one(fmt, np.ascontiguousarray(x[e]), np.ascontiguousarray(im[e]))
                                            for e in range(x.shape[0])])).to(dev)
            objs[name][0].append(objective(Wp, q_g, Hb).cpu())
            objs[name][1].append(objective(Wp, pl, Hb).cpu())
        del Hi, Wb
    return ({k: torch.cat(v) for k, v in out.items()},
            {k: (torch.cat(a), torch.cat(b)) for k, (a, b) in objs.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--text", required=True)
    ap.add_argument("--chunks", type=int, default=400)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--spread", action="store_true", help="chunks evenly spaced over the text")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=24, help="chunks per forward batch")
    ap.add_argument("--layers", default="0-39", help="quantize layers lo-hi (the forward runs 0..hi)")
    ap.add_argument("--prior", type=float, default=256.0, help="pseudo-tokens of the pooled Hessian per expert")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--eb", type=int, default=32, help="experts per GPTQ batch")
    ap.add_argument("--rotate", action="store_true", help="random-sign Hadamard on the input dim (seed 1000+layer)")
    ap.add_argument("--scale-search", action="store_true", help="weighted-MSE q5g64 scale search per group")
    ap.add_argument("--fmt", default="q5g64", choices=("q5g64", "kq"),
                    help="kq: llama.cpp K-quant grid; saves kq.gate Q5_K, kq.up Q5_K + Q4_K, kq.down Q5_K")
    ap.add_argument("--only", default=None, choices=("gate_up", "down"), help="quantize one projection only")
    ap.add_argument("--hessian-only", action="store_true",
                    help="no GPTQ: save each layer's Hessians to OUT/H{layer}.pt (Hg, Hd: r^2-weighted; Hg1, Hd1: r-weighted)")
    a = ap.parse_args()
    if a.fmt == "kq" and (a.only or a.rotate):
        ap.error("--fmt kq quantizes gate_up and down unrotated: --only / --rotate do not apply")
    global WEIGHT1, SCALE_CANDS
    WEIGHT1 = a.hessian_only
    if a.scale_search:
        SCALE_CANDS = tuple(0.80 + 0.025 * i for i in range(11))
    torch.set_num_threads(a.threads)
    M.Qwen4MoeTextExperts.forward = experts_forward_with_hessian
    lo, hi = (int(v) for v in a.layers.split("-"))
    os.makedirs(a.out, exist_ok=True)
    fname = "H{}.pt" if a.hessian_only else "L{}.pt"
    if all(os.path.exists(os.path.join(a.out, fname.format(i))) for i in range(lo, hi + 1)):
        print(f"layers {lo}-{hi} already in {a.out}; nothing to do", flush=True)
        return

    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    cfg._attn_implementation = "eager"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
    ids_all = tok(open(a.text).read(), add_special_tokens=False)["input_ids"]
    T = a.ctx
    nck = min(a.chunks, len(ids_all) // T)
    tot = len(ids_all) // T   # --spread: nck chunks evenly spaced over the whole text, not the first nck
    pick = [round(j * (tot - 1) / max(1, nck - 1)) for j in range(nck)] if a.spread else range(nck)
    chunks = [ids_all[i * T:(i + 1) * T] for i in pick]
    print(f"{len(ids_all)} calibration tokens; using {nck} x {T}", flush=True)
    ck = Ckpt(a.model)
    t0 = time.time()
    dev = torch.device(a.device)
    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    batches = []
    for b0 in range(0, len(chunks), a.batch):
        cb = chunks[b0:b0 + a.batch]
        ids = torch.tensor(cb)
        B = ids.shape[0]
        emb = torch.stack([ck.rows(f"{LM}embed_tokens.weight", c).float() for c in cb])
        position_ids = torch.arange(T).view(1, 1, -1).expand(4, B, -1)[1:]
        mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        am = create_compression_mask(**mk)
        cm = create_recurrent_attention_mask(**mk)
        ple_ids = ids if cm is None else torch.where(cm.bool(), ids, eos)
        mv = lambda t: t.to(dev) if torch.is_tensor(t) else (tuple(mv(x) for x in t) if isinstance(t, tuple) else t)
        batches.append({"h": emb.repeat(1, 1, cfg.hc_count),
                        "kw": dict(position_embeddings=mv(rotary(emb, position_ids)), attention_mask=mv(am),
                                   conv_mask=mv(cm), cache=None, ple_input_ids=mv(ple_ids))})
    with torch.no_grad():
        for i in range(hi + 1):
            layer = model.layers[i]
            prefix = f"{LM}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = LazyNgram(ck, f"{prefix}ple.ple_embedding.ngram_embedding.")
            load_module(layer, ck, prefix, skip=("ngram_embedding.shard_",))
            layer.to(dev)
            STATS.clear()
            for bt in batches:
                bt["h"] = layer(bt["h"].to(dev), **bt["kw"]).cpu()
            path = os.path.join(a.out, fname.format(i))
            if i >= lo and a.hessian_only and not os.path.exists(path):
                torch.save({k: v.cpu() for k, v in STATS.items()}, path + ".tmp")
                os.replace(path + ".tmp", path)
                print(f"layer {i:2d} Hessians saved  t={time.time() - t0:.0f}s", flush=True)
            elif i >= lo and not os.path.exists(path):
                ex = next(m for m in layer.modules() if isinstance(m, M.Qwen4MoeTextExperts))
                n = STATS["n"]
                layer.to("cpu")   # room for the GPTQ batches
                t1 = time.time()
                rec = {"n": n.cpu().clone(), "obj": {}}
                if a.fmt == "kq":
                    F = ex.gate_up_proj.shape[1] // 2
                    rec["kq"] = {}
                    for name, W0, H, parts in (
                            ("gate_up", ex.gate_up_proj.data, STATS["Hg"],
                             [("gate/Q5_K", 0, F, "Q5_K"), ("up/Q5_K", F, 2 * F, "Q5_K"), ("up/Q4_K", F, 2 * F, "Q4_K")]),
                            ("down", ex.down_proj.data, STATS["Hd"], [("down/Q5_K", 0, ex.down_proj.shape[1], "Q5_K")])):
                        blks, objs = quantize_kq(W0, H, n, a.prior, a.damp, a.eb, dev, parts)
                        for k, v in blks.items():
                            rec["kq"][k] = v
                            og, opl = objs[k]
                            rec["obj"][k] = {"gptq": og, "plain": opl}
                            print(f"layer {i:2d} {k:10s} calib error GPTQ/plain {og.sum() / opl.sum():.3f}", flush=True)
                    torch.save(rec, path + ".tmp")
                    os.replace(path + ".tmp", path)
                    print(f"layer {i:2d} done: GPTQ {time.time() - t1:.0f}s  t={time.time() - t0:.0f}s", flush=True)
                    STATS.clear()
                    layer.to("cpu")
                    model.layers[i] = nn.Identity()
                    torch.cuda.empty_cache() if dev.type == "cuda" else None
                    continue
                for name, W0, H, prior in (("gate_up", ex.gate_up_proj.data, STATS["Hg"], a.prior),
                                           ("down", ex.down_proj.data, STATS["Hd"], a.prior)):
                    if a.only and name != a.only:
                        continue
                    Rm = hadamard(W0.shape[-1], 1000 + i) if a.rotate else None
                    u, s, og, orr = quantize(W0, H, n, prior, a.damp, a.eb, dev, Rm)
                    rec[name] = {"u": u, "s": s}
                    rec["obj"][name] = {"gptq": og, "rtn": orr}
                    print(f"layer {i:2d} {name:7s} calib error GPTQ/RTN {og.sum() / orr.sum():.3f} "
                          f"(median expert {(og / orr.clamp_min(1e-30)).median():.3f})", flush=True)
                torch.save(rec, path + ".tmp")
                os.replace(path + ".tmp", path)
                print(f"layer {i:2d} done: GPTQ {time.time() - t1:.0f}s  t={time.time() - t0:.0f}s", flush=True)
            else:
                print(f"layer {i:2d} forward only  t={time.time() - t0:.0f}s", flush=True)
            STATS.clear()
            layer.to("cpu")
            model.layers[i] = nn.Identity()
            torch.cuda.empty_cache() if dev.type == "cuda" else None


if __name__ == "__main__":
    main()
