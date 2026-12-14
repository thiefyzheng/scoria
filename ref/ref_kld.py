#!/usr/bin/env python3
"""KLD of scoria weight encodings vs the BF16 model, on the CPU, with transformers' qwen4_moe modules.

For each decoder layer: load the BF16 weights once, run the BF16 stream, fake-quantize the weights in place
(encode -> decode with convert/scoria_pack.py), run the quantized stream. Two residual streams advance side by
side, so each layer is read from disk once. Reports mean / p99 KLD(P_bf16 || P_quant) and top-1 agreement over
the second half of each chunk (the llama-perplexity convention).

usage: ref_kld.py --text data.txt --chunks 2 --ctx 512 --spec experts=q4g32,dense=i8g64,ple=q8_0 [--spec ...]
Several --spec values share one BF16 stream.
"""
import argparse, json, os, re, sys, time
import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "convert"))
import scoria_pack as SP
from ref_forward import Ckpt, LazyNgram, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data

DENSE = re.compile(r"(q_proj|k_proj|v_proj|o_proj|index_qk_proj|in_proj_qkv|in_proj_z|out_proj|"
                   r"shared_expert\.(gate|up|down)_proj|input_mix_weight_up|input_mix_weight_down|"
                   r"block_inject_weight|key_proj|value_proj|fc_embedding|fc_hidden)\.weight$")


def dense_class(n):
    if "hyper_connection" in n or "input_mix" in n or "block_inject" in n:   # hc; sub-classes hcd / hcu / hcb
        return "hcd" if "input_mix_weight_down" in n else "hcu" if "input_mix_weight_up" in n else "hcb"
    if "self_attn" in n:
        return "attn"
    if "linear_attn" in n:
        return "gdn"
    if "shared_expert" in n:
        return "shexp"
    if "ple." in n:
        return "pleproj"
    return "dense"


def parse_spec(s):
    d = {"experts": "bf16", "dense": "bf16", "ple": "bf16", "head": None, "hc": None,
         "attn": None, "gdn": None, "shexp": None, "pleproj": None, "egu": None, "edn": None, "eg": None, "eu": None,
         "gguf": None, "gguf_experts": None, "act": None,
         "hcd": None, "hcu": None, "hcb": None}
    for kv in s.split(","):
        k, v = kv.split("=")
        d[k] = v
    for k in ("head", "hc", "attn", "gdn", "shexp", "pleproj"):
        if d[k] is None:
            d[k] = d["dense"]
    for k in ("hcd", "hcu", "hcb"):   # input_mix_weight_down / _up, block_inject_weight (default: hc)
        if d[k] is None:
            d[k] = d["hc"]
    for k in ("egu", "edn"):
        if d[k] is None:
            d[k] = d["experts"]
    for k in ("eg", "eu"):   # gate / up halves of gate_up_proj separately (default: egu)
        if d[k] is None:
            d[k] = d["egu"]
    return d


def fq(w, enc):
    if enc in ("bf16", None):
        return w
    if enc == "f16":  # control: fp16 rounding (~5e-4 relative), far below int8
        return w.half().float()
    if enc.startswith("noise"):  # control: w * (1 + eps * N(0,1)), deterministic per tensor shape
        eps = float(enc[5:])
        gen = torch.Generator().manual_seed(int(w.numel()) % 2**31)
        return w * (1 + eps * torch.randn(w.shape, generator=gen))
    if enc == "nvfp4":   # approximation of Basalt's experts: E2M1 codes, E4M3 scale per 16, FP32 scale per matrix, RTN
        return fq_nvfp4(w)
    if enc == "mxfp4":   # OCP MXFP4: E2M1 codes, power-of-two (E8M0) scale per 32 along K, RTN; 4.25 bpw
        return fq_mxfp4(w)
    m = re.fullmatch(r"hqq(\d)g(\d+)", enc)   # HQQ: asymmetric b-bit per G, fp16 scale + zero, zero by half-quadratic solve
    if m:
        return fq_hqq(w, int(m.group(1)), int(m.group(2)))
    if enc == "fp8row":  # E4M3 codes, one scale per row (amax / 448)
        sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.0
        return (w / sc).to(torch.float8_e4m3fn).float() * sc
    if enc == "q4g32s":
        return SP.dec_q4g32(SP.enc_q4g32s(w), list(w.shape))
    m = re.fullmatch(r"q(\d)g(\d+)(a?)", enc)
    if m and not SP.is_quant(enc):   # research-only layouts; real .scoria encodings round-trip through the packer
        return SP.fq_qbits(w, int(m.group(1)), int(m.group(2)), asym=bool(m.group(3)))
    return SP.decode(SP.encode(w, enc), enc, list(w.shape))


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fq_nvfp4(w):
    if w.dim() == 3:   # experts: one FP32 scale per expert matrix
        return torch.stack([fq_nvfp4(w[e]) for e in range(w.shape[0])])
    shp = w.shape
    x = w.float().reshape(-1, 16)
    gs = x.abs().max().clamp_min(1e-30) / (6.0 * 448.0)
    bs = (x.abs().amax(-1, keepdim=True) / 6.0 / gs).to(torch.float8_e4m3fn).float() * gs
    q = x / bs.clamp_min(1e-30)
    mag = E2M1[(q.abs()[..., None] - E2M1).abs().argmin(-1)]
    return (torch.sign(q) * mag * bs).reshape(shp)


def fq_mxfp4(w):
    shp = w.shape
    x = w.float().reshape(-1, 32)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    bs = torch.exp2(torch.floor(torch.log2(amax)) - 2)   # OCP spec: 2^(floor(log2 amax) - emax_elem), emax(E2M1) = 2
    q = (x / bs).clamp(-6, 6)
    mag = E2M1[(q.abs()[..., None] - E2M1).abs().argmin(-1)]
    return (torch.sign(q) * mag * bs).reshape(shp).to(w.dtype)


def _hqq_rows(x, b, iters=20, lp=0.7, beta=10.0, kappa=1.01):
    """HQQ (Badri & Shaji 2023, optimize_weights_proximal_legacy): scale fixed at range / qmax, zero refined by a
    half-quadratic solve with an lp<1 shrinkage of the error; keeps the best zero seen. Scale and zero stored in fp16."""
    qmax = 2 ** b - 1
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    const = mx == mn   # constant (e.g. all-zero) groups: stored exactly as their fp16 value
    # fp16 scale; 2^-24 (the smallest fp16 subnormal) keeps tiny ranges from rounding to 0 (1e-8 did: NaN zeros)
    s = torch.where(const, torch.ones_like(mn), (mx - mn) / qmax).half().float().clamp_min(2.0 ** -24)
    fz = lambda z: z.clamp(-65504, 65504).half().float()   # the zero as stored (fp16)
    z = (-mn / s)
    best_e = torch.full_like(mn, float("inf")); best_z = fz(z)
    for it in range(iters + 1):
        zh = fz(z)   # score the stored zero, including the last update
        err = (x - ((x / s + zh).round().clamp(0, qmax) - zh) * s).abs().mean(-1, keepdim=True)
        upd = err < best_e
        best_e = torch.where(upd, err, best_e); best_z = torch.where(upd, zh, best_z)
        if it == iters:
            break
        q = (x / s + z).round().clamp(0, qmax)
        e = x - (q - z) * s
        ae = e.abs()
        e = torch.sign(e) * torch.relu(ae - (1.0 / beta) * ae.clamp_min(1e-12).pow(lp - 1))
        z = (q - (x - e) / s).mean(-1, keepdim=True)
        beta *= kappa
    out = ((x / s + best_z).round().clamp(0, qmax) - best_z) * s
    return torch.where(const, mn.half().float().expand_as(x), out)


def fq_hqq(w, b, G):
    dev = torch.device("cuda") if torch.cuda.is_available() else w.device
    flat = w.reshape(-1, G)
    out = torch.empty(flat.shape, dtype=w.dtype, device=w.device)
    step = 1 << 19
    for i in range(0, flat.shape[0], step):
        out[i:i + step] = _hqq_rows(flat[i:i + step].to(dev).float(), b).to(w.device, w.dtype)
    return out.reshape(w.shape)


QCACHE = os.environ.get("SCORIA_QCACHE", os.path.join(WS, "refout", "qcache"))   # "" disables
IMATRIX = os.environ.get("SCORIA_IMATRIX", os.path.join(WS, "gguf/imatrix-calv3.gguf"))
IMATRIX2 = os.environ.get("SCORIA_IMATRIX2")   # second imatrix, for "...w2" specs (.pt only)
_imat = None
_imat2 = None


def imat2(layer_idx, which):
    global _imat2
    if which == "up":
        which = "gate"
    if _imat2 is None:
        _imat2 = torch.load(IMATRIX2)
    v = _imat2[layer_idx][which].clone()
    seen = _imat2[layer_idx]["n"] > 0
    if (~seen).any():
        v[~seen] = v[seen].mean(0)
    return v


def imat(layer_idx, which):
    """mean squared expert input [256, K] (which: gate|up|down): scoria's own .pt imatrix (ref_imatrix.py) or llama.cpp's"""
    if which == "up":   # gate and up share their input
        which = "gate"
    global _imat
    if IMATRIX.endswith(".pt"):
        if _imat is None:
            _imat = torch.load(IMATRIX)
        v = _imat[layer_idx][which].clone()
        seen = _imat[layer_idx]["n"] > 0
        if (~seen).any():   # experts the calibration never routed to: the layer's mean
            v[~seen] = v[seen].mean(0)
        return v
    if _imat is None:
        sys.path.insert(0, os.path.join(WS, "llama.cpp/gguf-py"))
        from gguf import GGUFReader
        r = GGUFReader(IMATRIX)
        _imat = {t.name: np.array(t.data) for t in r.tensors if "_exps" in t.name}
    s2 = _imat[f"blk.{layer_idx}.ffn_{which}_exps.weight.in_sum2"]
    c = _imat[f"blk.{layer_idx}.ffn_{which}_exps.weight.counts"].reshape(-1, 1)
    return torch.from_numpy(s2 / np.maximum(c, 1)).float()


_gptq = {}


def _gptq_layer(layer_idx, src=""):
    """src "" -> SCORIA_GPTQ, "2" -> SCORIA_GPTQ2 (one layer per source cached at a time, ~0.8 GB each)"""
    key = (src, layer_idx)
    if key not in _gptq:
        for k in [k for k in _gptq if k[0] == src]:
            del _gptq[k]
        _gptq[key] = torch.load(os.path.join(os.environ["SCORIA_GPTQ" + src], f"L{layer_idx}.pt"))
    return _gptq[key]


def by_layer(enc, layer_idx):
    """per-layer recipe: "A@0-15+B@16-39" -> A for layers 0..15, B for 16..39 (no @: every layer)"""
    if "@" not in enc:
        return enc
    for part in enc.split("+"):
        e, rng = part.split("@")
        lo, hi = (int(v) for v in rng.split("-"))
        if lo <= layer_idx <= hi:
            return e
    raise ValueError(f"recipe {enc} does not cover layer {layer_idx}")


def hadamard(K, seed):
    """orthonormal random-sign Hadamard R = H_K diag(s) / sqrt(K) (Sylvester; K a power of 2), float32"""
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < K:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).double()
    return (H * s[None, :] / K ** 0.5).float()


def fq_expert(w, enc, layer_idx, which):
    enc = by_layer(enc, layer_idx)
    if enc.startswith("R"):   # R<enc>: quantize W R^T (R a random-sign Hadamard on the input dim), rotate back.
        # Same as the engine rotating each expert's input x -> R x at runtime and storing Q(W R^T).
        K = w.shape[-1]
        R = hadamard(K, 1000 + layer_idx)
        wr = (w.float().reshape(-1, K) @ R.T).reshape(w.shape)
        return (fq_expert(wr, enc[1:], layer_idx, which).float().reshape(-1, K) @ R).reshape(w.shape)
    m = re.fullmatch(r"(Q[45]_K)g(2?)", enc)   # K-quant GPTQ blocks, ref_gptq.py --fmt kq (SCORIA_GPTQ / SCORIA_GPTQ2)
    if m:
        import ggml_q
        kq = _gptq_layer(layer_idx, m.group(2))["kq"]
        def part(nm, rows):
            b = kq[f"{nm}/{m.group(1)}"]
            if b.shape[1] != rows:
                raise ValueError(f"{enc}: {nm} has {b.shape[1]} rows, expected {rows}")
            E_, R_, nb, nby = b.shape
            y = ggml_q._deq(m.group(1), b.contiguous().numpy().reshape(-1), E_ * R_, nb * 256)
            return torch.from_numpy(y).reshape(E_, R_, nb * 256)
        if which == "down":
            return part("down", w.shape[1])
        if which == "up":
            return part("up", w.shape[1])
        if w.shape[1] == 1024:   # whole gate_up: gate rows then up rows
            return torch.cat([part("gate", 512), part("up", 512)], 1)
        return part("gate", w.shape[1])
    m = re.fullmatch(r"ik\.(IQ\d_KS?S?|Q\d_K)(w2?)?", enc)   # ik_llama.cpp IQK types (ref/ik_q.py); w / w2: imatrix
    if m:
        import ik_q
        os.environ.setdefault("SCORIA_TMP", os.path.join(WS, "refout", "tmp"))
        os.makedirs(os.environ["SCORIA_TMP"], exist_ok=True)
        imp = None
        if m.group(2) == "w":
            imp = imat(layer_idx, which)
        elif m.group(2) == "w2":
            imp = imat2(layer_idx, which)
        return ik_q.fq(w, m.group(1), imp, threads=8)
    m = re.fullmatch(r"(Q[3-6]_K|IQ4_XS|Q8_0)w2", enc)   # llama.cpp's quantizer with the second imatrix
    if m:
        import ggml_q, hashlib
        cache = None
        if QCACHE:
            tag = hashlib.sha1(f"{w.shape}{w.reshape(-1)[::7919].double().sum().item():.12e}"
                               f"{w.reshape(-1)[1::104729].double().sum().item():.12e}".encode()).hexdigest()[:12]
            cache = os.path.join(QCACHE, os.path.basename(IMATRIX2), f"L{layer_idx}-{which}-{m.group(1)}-{tag}.npy")
        return ggml_q.fq_ggml(w, m.group(1), imat2(layer_idx, which), cache=cache)
    m = re.fullmatch(r"(Q[3-6]_K|IQ4_XS|Q8_0)(w?)", enc)   # llama.cpp's quantizer; ...w: with our imatrix
    if m:
        import ggml_q, hashlib
        cache = None
        if QCACHE:   # quantized bytes cached per (tensor contents, type, imatrix)
            tag = hashlib.sha1(f"{w.shape}{w.reshape(-1)[::7919].double().sum().item():.12e}"
                               f"{w.reshape(-1)[1::104729].double().sum().item():.12e}".encode()).hexdigest()[:12]
            im = os.path.basename(IMATRIX) if m.group(2) else "noimat"
            cache = os.path.join(QCACHE, im, f"L{layer_idx}-{which}-{m.group(1)}-{tag}.npy")
        return ggml_q.fq_ggml(w, m.group(1), imat(layer_idx, which) if m.group(2) else None, cache=cache)
    if enc == "q5g64g":   # GPTQ-rounded q5g64 from ref_gptq.py (directory SCORIA_GPTQ)
        rec = _gptq_layer(layer_idx)
        part = rec["gate_up" if which == "gate" else "down"]
        u, s = part["u"], part["s"]
        if tuple(u.shape) != tuple(w.shape):
            raise ValueError(f"q5g64g: {which} is {tuple(w.shape)}, GPTQ file has {tuple(u.shape)} (split gate/up?)")
        E, R, K = u.shape
        return ((u.float() - 16.0).reshape(E, R, K // 64, 64) * s.float()[..., None]).reshape(E, R, K)
    if enc == "q4g32w":
        return SP.dec_q4g32(SP.enc_q4g32w(w, imat(layer_idx, which)), list(w.shape))
    m = re.fullmatch(r"q(\d)g(\d+)(a?)(w|s)", enc)   # ...w: imatrix-weighted search; ...s: unweighted search
    if m:
        imp = imat(layer_idx, which) if m.group(4) == "w" else None
        return SP.fq_qbits_w(w, int(m.group(1)), int(m.group(2)), imp, asym=bool(m.group(3)))
    return fq(w, enc)


_gguf = {}


def gguf_src(path):
    """gguf=PATH spec: every weight the GGUF holds quantized, dequantized (gguf_src.py)"""
    if path not in _gguf:
        from gguf_src import GGUFSource
        _gguf[path] = GGUFSource(path)
    return _gguf[path]


def fake_quant_layer(layer, spec, layer_idx=None):
    if spec["gguf"]:
        src = gguf_src(spec["gguf"])
        with torch.no_grad():
            for n, p in layer.named_parameters():
                v = src.layer_param(layer_idx, n, p.data) if layer_idx is not None else src.mixer_param(n, p.data)
                if v is not None:
                    p.copy_(v)
        return
    with torch.no_grad():
        for n, p in layer.named_parameters():
            if spec["gguf_experts"] and layer_idx is not None and n.endswith(("experts.gate_up_proj", "experts.down_proj")):
                v = gguf_src(spec["gguf_experts"]).layer_param(layer_idx, n, p.data)   # this GGUF's routed experts only
                if v is not None:
                    p.copy_(v)
                continue
            if n.endswith("experts.gate_up_proj"):
                if spec["eg"] == spec["eu"]:
                    p.copy_(fq_expert(p.data, spec["eg"], layer_idx, "gate"))
                else:   # rows [0, F) gate, [F, 2F) up along the 2F dim
                    d = [i for i, n_ in enumerate(p.shape) if n_ == 1024][0]
                    g, u = p.data.split(512, dim=d)
                    p.copy_(torch.cat([fq_expert(g.contiguous(), spec["eg"], layer_idx, "gate"),
                                       fq_expert(u.contiguous(), spec["eu"], layer_idx, "up")], dim=d))
            elif n.endswith("experts.down_proj"):
                p.copy_(fq_expert(p.data, spec["edn"], layer_idx, "down"))
            elif DENSE.search(n):   # per-layer recipes too ("A@0-19+B@20-39"); the final mixer and MTP count as layer 39
                p.copy_(fq(p.data, by_layer(spec[dense_class(n)], 39 if layer_idx is None else min(layer_idx, 39))))


class GGUFNgram(nn.Module):
    """the GGUF's own n-gram table rows (same global row order as the checkpoint's shards)"""
    def __init__(self, src):
        super().__init__()
        self.src = src
        self.register_buffer("weight", torch.zeros(1), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        return self.src.rows("per_layer_token_embd.weight", flat).reshape(*ids.shape, -1).to(self.weight.device)


class FQNgram(nn.Module):
    def __init__(self, inner, enc):
        super().__init__()
        self.inner, self.enc = inner, enc
        self.register_buffer("weight", torch.zeros(1), persistent=False)

    def forward(self, ids):
        rows = self.inner(ids).cpu()
        if self.enc == "bf16":
            return rows.to(self.weight.device)
        sh = rows.shape
        return fq(rows.reshape(-1, sh[-1]), self.enc).reshape(sh).to(self.weight.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--text", required=True)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=None, help="json results")
    ap.add_argument("--layers", type=int, default=None, help="stop after N layers (timing/debug; KLD meaningless)")
    ap.add_argument("--device", default="cpu", help="run the layer forwards on this torch device (e.g. cuda); "
                    "fake quantization stays on the CPU")
    ap.add_argument("--ckpt", default=None, help="per-layer checkpoint file (default: <out>.ckpt); resumes from it")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    specs = [parse_spec(s) for s in a.spec]

    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    cfg._attn_implementation = "eager"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
    ids_all = tok(open(a.text).read(), add_special_tokens=False)["input_ids"]
    T = a.ctx
    chunks = [ids_all[i * T:(i + 1) * T] for i in range(a.chunks)]
    input_ids = torch.tensor(chunks)  # [B, T], independent sequences
    B = input_ids.shape[0]
    ck = Ckpt(a.model)
    t0 = time.time()

    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)
    emb = torch.stack([ck.rows(f"{LM}embed_tokens.weight", c).float() for c in chunks])
    position_ids = torch.arange(T).view(1, 1, -1).expand(4, B, -1)[1:]
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
    masks = {"indexed_attention": create_compression_mask(**mk),
             "linear_attention": create_recurrent_attention_mask(**mk)}
    conv_mask = masks["linear_attention"]
    ple_ids = input_ids
    if conv_mask is not None:
        eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        ple_ids = torch.where(conv_mask.bool(), input_ids, eos)
    pos_emb = rotary(emb, position_ids)
    h0 = emb.repeat(1, 1, cfg.hc_count)
    hs = [h0.clone() for _ in range(1 + len(specs))]  # 0 = bf16
    for j, sp in enumerate(specs):   # a GGUF's own token embedding
        if sp["gguf"]:
            src = gguf_src(sp["gguf"])
            e = torch.stack([src.rows("token_embd.weight", c) for c in chunks])
            print(f"spec {j}: token embedding from the GGUF ({src.qtype('token_embd.weight').name}), "
                  f"rel diff {((e - emb).norm() / emb.norm()).item():.4f}", flush=True)
            hs[j + 1] = e.repeat(1, 1, cfg.hc_count)

    ckpt = a.ckpt or (a.out + ".ckpt" if a.out else None)
    key = dict(spec=a.spec, chunks=a.chunks, ctx=a.ctx, text=os.path.abspath(a.text), imatrix=IMATRIX,
               gptq=os.environ.get("SCORIA_GPTQ"))
    # inputs added to the key later: only when set, so checkpoints written before still resume
    for k, v in (("imatrix2", IMATRIX2), ("gptq2", os.environ.get("SCORIA_GPTQ2")),
                 ("model", os.path.abspath(a.model) if os.path.abspath(a.model) != os.path.abspath(ap.get_default("model")) else None)):
        if v:
            key[k] = v
    start = 0
    if ckpt and os.path.exists(ckpt):
        c = torch.load(ckpt)
        if c["key"] == key:
            hs, start = [h.to(a.device) for h in c["hs"]], c["layer"] + 1
            print(f"resuming from checkpoint {ckpt}: layers 0-{c['layer']} done", flush=True)
        else:
            print(f"checkpoint {ckpt} is for a different run; ignoring it", flush=True)

    dev = torch.device(a.device)
    mv = lambda t: t.to(dev) if torch.is_tensor(t) else (tuple(mv(x) for x in t) if isinstance(t, tuple) else t)
    hs = [h.to(dev) for h in hs]
    pos_emb, conv_mask, ple_ids = mv(pos_emb), mv(conv_mask), mv(ple_ids)
    masks = {k: mv(v) for k, v in masks.items()}

    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            if a.layers is not None and i >= a.layers:
                break
            if i < start:
                model.layers[i] = nn.Identity()
                continue
            layer = model.layers[i]
            prefix = f"{LM}layers.{i}."
            lazy = None
            if layer.ple is not None:
                lazy = LazyNgram(ck, f"{prefix}ple.ple_embedding.ngram_embedding.")
                layer.ple.ple_embedding.ngram_embedding = lazy
            load_module(layer, ck, prefix, skip=("ngram_embedding.shard_",))
            kw = dict(position_embeddings=pos_emb, attention_mask=masks["indexed_attention"], conv_mask=conv_mask,
                      cache=None, ple_input_ids=ple_ids)
            layer.to(dev)
            hs[0] = layer(hs[0], **kw)
            layer.to("cpu")
            orig = {n: p.data.clone() for n, p in layer.named_parameters()} if len(specs) > 1 else None
            for j, sp in enumerate(specs):
                if j > 0:
                    for n, p in layer.named_parameters():
                        p.data.copy_(orig[n])
                fake_quant_layer(layer, sp, i)
                if lazy is not None:
                    layer.ple.ple_embedding.ngram_embedding = (GGUFNgram(gguf_src(sp["gguf"])) if sp["gguf"]
                                                               else FQNgram(lazy, sp["ple"]))
                layer.to(dev)
                if sp["act"] == "bf16":   # control: bf16 matmuls (what a bf16 GPU engine computes), weights untouched
                    with torch.autocast(dev.type, dtype=torch.bfloat16):
                        hs[j + 1] = layer(hs[j + 1], **kw).float()
                else:
                    hs[j + 1] = layer(hs[j + 1], **kw)
                layer.to("cpu")
                if lazy is not None:
                    layer.ple.ple_embedding.ngram_embedding = lazy
            model.layers[i] = nn.Identity()
            d = [((h - hs[0]).norm() / hs[0].norm()).item() for h in hs[1:]]
            print(f"layer {i:2d} rel-diff {' '.join(f'{x:.4f}' for x in d)}  t={time.time() - t0:.0f}s", flush=True)
            # GBs per write: every SCORIA_CKPT_EVERY layers (default 10), so small dirty-page limits don't stall the run
            if ckpt and ((i + 1) % max(1, int(os.environ.get("SCORIA_CKPT_EVERY", "10"))) == 0):
                torch.save({"key": key, "layer": i, "hs": [h.cpu() for h in hs]}, ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)

        hs = [h.cpu() for h in hs]   # mixer + head on the CPU
        mixer = load_module(model.hyper_connection_mixer, ck, f"{LM}hyper_connection_mixer.")
        W = ck.get("lm_head.weight").float()
        half = slice(T // 2, T - 1)  # predict tokens in the second half
        tgt = input_ids[:, T // 2 + 1:]
        # log-softmax over the full vocab is ~250 MB per chunk: score one chunk at a time
        # (all chunks at once took >30 GB of RAM at 24 chunks and pushed the desktop into swap)
        mixed0 = mixer(hs[0])[:, half]               # [B, n, hidden]; small
        mx = model.hyper_connection_mixer
        heads = []
        Wcache = {}
        for j, sp in enumerate(specs):
            saved = {n: p.data.clone() for n, p in mx.named_parameters()}
            fake_quant_layer(mx, sp)               # mixer's down/up matrices are dense too
            mixed_j = mx(hs[j + 1])[:, half]
            for n, p in mx.named_parameters():
                p.data.copy_(saved[n])
            hk = "gguf:" + sp["gguf"] if sp["gguf"] else sp["head"]
            if hk not in Wcache:
                if sp["gguf"]:
                    hw = gguf_src(sp["gguf"]).head(W)
                    Wcache[hk] = W if hw is None else hw
                else:
                    Wcache[hk] = fq(W, sp["head"])
            heads.append((mixed_j, hk))
        del hs
        nS = len(specs)
        kl2 = torch.zeros(nS, B, tgt.shape[1])
        top = torch.zeros(nS, B, tgt.shape[1], dtype=torch.bool)
        nll = torch.zeros(nS, B, tgt.shape[1])
        ref_nll = torch.zeros(B, tgt.shape[1])
        for c in range(B):
            ref_lp = torch.log_softmax(mixed0[c] @ W.T, dim=-1)
            ref_p, ref_top = ref_lp.exp(), ref_lp.argmax(-1)
            ref_nll[c] = -ref_lp.gather(-1, tgt[c][:, None])[:, 0]
            for j, (mj, hk) in enumerate(heads):
                lp = torch.log_softmax(mj[c] @ Wcache[hk].T, dim=-1)
                kl2[j, c] = (ref_p * (ref_lp - lp)).sum(-1)
                top[j, c] = lp.argmax(-1) == ref_top
                nll[j, c] = -lp.gather(-1, tgt[c][:, None])[:, 0]
                del lp
            del ref_lp, ref_p
        ppl_ref = torch.exp(ref_nll.mean()).item()
        results = []
        kls = {}
        for j, sp in enumerate(specs):
            kl = kl2[j].flatten()
            kls[f"s{j}"] = kl2[j].numpy()
            cm = kl2[j].mean(-1)   # chunks are independent; tokens within a chunk are not
            r = dict(spec=a.spec[j], kld_mean=kl.mean().item(), kld_p99=kl.quantile(0.99).item(),
                     kld_se=(cm.std() / B ** 0.5).item() if B > 1 else float("nan"),
                     top1=top[j].float().mean().item() * 100,
                     ppl_ratio=torch.exp(nll[j].mean()).item() / ppl_ref)
            results.append(r)
            print(f"{r['spec']:50s} KLD {r['kld_mean']:.5f} ±{r['kld_se']:.5f}  p99 {r['kld_p99']:.4f}  top1 {r['top1']:.2f}%  "
                  f"PPL ratio {r['ppl_ratio']:.4f}", flush=True)
        for path, src in _gguf.items():
            worst = sorted(src.log, key=lambda x: -x[2])[:3]
            tags = sorted({t for _, t, _ in src.log})
            print(f"gguf {path.rsplit('/', 1)[-1]}: {len(src.log)} tensors mapped ({', '.join(tags)}); "
                  f"largest rel err {', '.join(f'{l} {r:.3f}' for l, _, r in worst)}")
        print(f"bf16 PPL (second halves) {ppl_ref:.3f}; {B}x{T} tokens; {time.time() - t0:.0f}s")
        if a.out:
            json.dump({"text": a.text, "chunks": B, "ctx": T, "ppl_bf16": ppl_ref, "results": results},
                      open(a.out, "w"), indent=1)
            import numpy as np   # per-token KLD for paired comparisons (ref/kld_compare.py)
            np.savez_compressed(a.out.rsplit(".json", 1)[0] + ".kl.npz", specs=np.array(a.spec), **kls)
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)   # finished: results are in --out


if __name__ == "__main__":
    main()
