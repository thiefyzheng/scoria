#!/usr/bin/env python3
"""Fast screening of expert quantizers by held-out output error (a proxy for the KLD run).

For one layer: the routed experts' BF16 weights, calibration Hessians (CAL/H{L}.pt from ref_gptq.py --hessian-only on
the calibration text) and held-out Hessians (TEST/H{L}.pt, same tool on text disjoint from both the calibration and
the KLD chunks). Each variant quantizes with the calibration statistics only; the score is

    rel = sum_e tr(dW_e Ht_e dW_e^T) / sum_e tr(W_e Ht_e W_e^T)

with Ht the held-out r^2-weighted Hessian: the relative squared error of the experts' contribution to the residual
stream on unseen tokens. Lower is better; it ignores how errors propagate through later layers.

Variants (comma list): rtn | rtnw (imatrix-weighted scale search, diag of the cal Hessian) | gptq[:prior=P,damp=D,h=r1|r2]
| Q5_K / Q4_K / IQ4_XS ... (llama.cpp, with the cal-Hessian diagonal as imatrix) ; prefix "rot+" applies a random-sign
Hadamard rotation of the input dim first (W -> W R^T, H -> R H R^T; scored in the rotated basis, which is equivalent).

usage: ref_screen.py --layer 0 --cal refout/hess-cal --test refout/hess-test --which gate_up \
                     --variants rtn,rtnw,gptq,rot+rtn,rot+gptq
"""
import argparse, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "convert"))
import ref_gptq as G
from ref_forward import Ckpt, LM

WS = os.environ.get("SCORIA_WORKSPACE", os.path.join(HERE, "..", ".."))



def fill_unseen(imp, n):
    """experts that saw no calibration token: the mean importance of the experts that did (1.0 if none did)"""
    seen = (n > 0).to(imp.device)
    fb = imp[seen].mean(0, keepdim=True) if seen.any() else torch.ones_like(imp[:1])
    return torch.where(seen[:, None], imp, fb)

def hadamard(K, seed, dev):
    """orthonormal random-sign Hadamard R = H_K diag(s) / sqrt(K) (Sylvester; K a power of 2)"""
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < K:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).double()
    return (H * s[None, :] / K ** 0.5).float().to(dev)


def parse_opts(v):
    name, _, rest = v.partition(":")
    opts = dict(kv.split("=") for kv in rest.split(";") if kv) if rest else {}
    return name, opts


def quant(W, Hc, n, name, opts, dev, layer, which):
    """W [E, R, K] fp32 on dev, Hc [E, K, K] cal Hessian on dev -> dequantized Q [E, R, K]"""
    if name == "rtn":
        return G.rtn(W)
    if name == "rtnw":
        import scoria_pack as SP
        imp = torch.diagonal(Hc, dim1=1, dim2=2) / n.clamp_min(1)[:, None].to(Hc.device)
        imp = fill_unseen(imp, n)
        return SP.fq_qbits_w(W.cpu(), 5, 64, imp.cpu()).to(dev)
    if name == "gptq":
        prior = float(opts.get("prior", 256)); damp = float(opts.get("damp", 0.01))
        G.SCALE_CANDS = tuple(0.80 + 0.025 * i for i in range(11)) if opts.get("ss") else None
        out = []
        for e0 in range(0, W.shape[0], 32):
            Hs = Hc[e0:e0 + 32] + prior * POOLED   # shrink toward the whole layer's pooled per-token Hessian
            Hi = G.hinv_upper(Hs, damp)
            u, s = G.gptq_q5g64(W[e0:e0 + 32].clone(), Hi)
            out.append(G.deq(u, s))
        return torch.cat(out)
    if name in ("gptqkao", "gptqk4ao"):   # act-order, static scales
        prior = float(opts.get("prior", 2048)); damp = float(opts.get("damp", 0.1))
        imp = torch.diagonal(Hc, dim1=1, dim2=2) / n.clamp_min(1)[:, None].to(Hc.device)
        imp = fill_unseen(imp, n)
        fmt = "Q4_K" if name == "gptqk4ao" else "Q5_K"
        return G.deq_kq(G.gptq_kq_actorder(W.clone(), Hc + prior * POOLED, imp, fmt, damp)).to(dev)
    if name in ("gptqk", "gptqk4"):   # GPTQ in llama.cpp's Q5_K grid (cal-Hessian diagonal as the imatrix for its scale search)
        prior = float(opts.get("prior", 2048)); damp = float(opts.get("damp", 0.1))
        imp = torch.diagonal(Hc, dim1=1, dim2=2) / n.clamp_min(1)[:, None].to(Hc.device)
        imp = fill_unseen(imp, n)
        out = []
        for e0 in range(0, W.shape[0], 32):
            Hi = G.hinv_upper(Hc[e0:e0 + 32] + prior * POOLED, damp)
            fmt = "Q4_K" if name == "gptqk4" else "Q5_K"
            out.append(G.deq_kq(G.gptq_kq(W[e0:e0 + 32].clone(), Hi, imp[e0:e0 + 32], fmt)).to(dev))
        return torch.cat(out)
    if name.startswith("ik."):   # ik_llama.cpp IQK types, cal-Hessian diagonal as the imatrix
        import ik_q
        imp = torch.diagonal(Hc, dim1=1, dim2=2) / n.clamp_min(1)[:, None].to(Hc.device)
        imp = fill_unseen(imp, n)
        return ik_q.fq(W.cpu(), name[3:], imp.cpu()).to(dev)
    if name[0] in "QI":   # llama.cpp types, cal-Hessian diagonal as the imatrix
        import ggml_q
        imp = torch.diagonal(Hc, dim1=1, dim2=2) / n.clamp_min(1)[:, None].to(Hc.device)
        imp = fill_unseen(imp, n)
        return ggml_q.fq_ggml(W.cpu(), name, imp.cpu()).to(dev)
    raise ValueError(name)


POOLED = None


def main():
    global POOLED
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--which", default="gate_up", choices=("gate_up", "down"))
    ap.add_argument("--variants", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--experts", type=int, default=256, help="first N experts only (quick runs)")
    ap.add_argument("--rows", default=None, help="lo-hi: only these output rows (gate_up: 0-512 gate, 512-1024 up)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    L = a.layer
    hk = "Hg" if a.which == "gate_up" else "Hd"
    cal = torch.load(os.path.join(a.cal, f"H{L}.pt"), mmap=True)
    test = torch.load(os.path.join(a.test, f"H{L}.pt"), mmap=True)
    ck = Ckpt(a.model)
    E = a.experts
    W = ck.get(f"{LM}layers.{L}.mlp.experts.{a.which}_proj")[:E].float()
    if a.rows:
        r0, r1 = (int(v) for v in a.rows.split("-"))
        W = W[:, r0:r1]
    W = W.contiguous().to(dev)
    n = cal["n"][:E]
    Ht = test[hk][:E].to(dev)
    print(f"layer {L} {a.which}: W {tuple(W.shape)}; cal tokens/expert median {n.median().item()} "
          f"min {n.min().item()}; test tokens/expert median {test['n'][:E].median().item()}", flush=True)
    base = torch.einsum("erk,ekl,erl->", W, Ht, W).item()
    K = W.shape[-1]
    R = hadamard(K, 1000 + L, dev)
    for v in a.variants.split(","):
        t0 = time.time()
        rot = v.startswith("rot+")
        name, opts = parse_opts(v[4:] if rot else v)
        hsel = hk + ("1" if opts.get("h") == "r1" else "")
        Hc = cal[hsel][:E].to(dev)
        tot = cal["n"].sum().clamp_min(1).double()
        acc = torch.zeros(cal[hsel].shape[1:], dtype=torch.float64)
        for e0 in range(0, cal[hsel].shape[0], 16):   # chunked: the whole layer in float64 would be 8.6 GB
            acc += cal[hsel][e0:e0 + 16].double().sum(0)
        POOLED = (acc / tot).float().to(dev)
        Wq_in, Ht_in = W, Ht
        if rot:
            Wq_in = W @ R.T
            Hc = R @ Hc @ R.T
            POOLED = R @ POOLED @ R.T
            Ht_in = R @ Ht @ R.T
        Q = quant(Wq_in, Hc, n, name, opts, dev, L, a.which)
        D = Wq_in - Q
        err = torch.einsum("erk,ekl,erl->e", D, Ht_in, D)
        werr = (D ** 2).sum().item() / (Wq_in ** 2).sum().item()
        rare = n < n.median()
        print(f"{v:32s} rel {err.sum().item() / base:.3e}   rare-half {err[rare].sum().item() / base:.3e}   "
              f"weight-MSE rel {werr:.3e}   {time.time() - t0:.0f}s", flush=True)
        del Hc, Q, D
        torch.cuda.empty_cache() if dev.type == "cuda" else None


if __name__ == "__main__":
    main()
