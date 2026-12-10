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
    if "hyper_connection" in n or "input_mix" in n or "block_inject" in n:
        return "hc"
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
         "gguf": None, "gguf_experts": None}
    for kv in s.split(","):
        k, v = kv.split("=")
        d[k] = v
    for k in ("head", "hc", "attn", "gdn", "shexp", "pleproj"):
        if d[k] is None:
            d[k] = d["dense"]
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
    if enc == "fp8row":  # E4M3 codes, one scale per row (amax / 448)
        sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.0
        return (w / sc).to(torch.float8_e4m3fn).float() * sc
    if enc == "q4g32s":
        return SP.dec_q4g32(SP.enc_q4g32s(w), list(w.shape))
    m = re.fullmatch(r"q(\d)g(\d+)(a?)", enc)
    if m and enc != "q4g32":
        return SP.fq_qbits(w, int(m.group(1)), int(m.group(2)), asym=bool(m.group(3)))
    shape = list(w.shape)
    if enc == "q4g32" and len(shape) == 3:
        return SP.decode(SP.encode(w, enc), enc, shape)
    return SP.decode(SP.encode(w, enc), enc, shape)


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


IMATRIX = os.path.join(WS, "gguf/imatrix-calv3.gguf")
_imat = None


def imat(layer_idx, which):
    """mean squared expert input [256, K] from llama.cpp's imatrix (which: gate|down)"""
    global _imat
    if _imat is None:
        sys.path.insert(0, os.path.join(WS, "llama.cpp/gguf-py"))
        from gguf import GGUFReader
        r = GGUFReader(IMATRIX)
        _imat = {t.name: np.array(t.data) for t in r.tensors if "_exps" in t.name}
    s2 = _imat[f"blk.{layer_idx}.ffn_{which}_exps.weight.in_sum2"]
    c = _imat[f"blk.{layer_idx}.ffn_{which}_exps.weight.counts"].reshape(-1, 1)
    return torch.from_numpy(s2 / np.maximum(c, 1)).float()


def fq_expert(w, enc, layer_idx, which):
    if enc == "q4g32w":
        return SP.dec_q4g32(SP.enc_q4g32w(w, imat(layer_idx, which)), list(w.shape))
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
                                       fq_expert(u.contiguous(), spec["eu"], layer_idx, "gate")], dim=d))
            elif n.endswith("experts.down_proj"):
                p.copy_(fq_expert(p.data, spec["edn"], layer_idx, "down"))
            elif DENSE.search(n):
                p.copy_(fq(p.data, spec[dense_class(n)]))


class GGUFNgram(nn.Module):
    """the GGUF's own n-gram table rows (same global row order as the checkpoint's shards)"""
    def __init__(self, src):
        super().__init__()
        self.src = src
        self.register_buffer("weight", torch.zeros(1), persistent=False)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        return self.src.rows("per_layer_token_embd.weight", flat).reshape(*ids.shape, -1)


class FQNgram(nn.Module):
    def __init__(self, inner, enc):
        super().__init__()
        self.inner, self.enc = inner, enc
        self.register_buffer("weight", torch.zeros(1), persistent=False)

    def forward(self, ids):
        rows = self.inner(ids)
        if self.enc == "bf16":
            return rows
        sh = rows.shape
        return fq(rows.reshape(-1, sh[-1]), self.enc).reshape(sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--text", required=True)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=None, help="json results")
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

    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            layer = model.layers[i]
            prefix = f"{LM}layers.{i}."
            lazy = None
            if layer.ple is not None:
                lazy = LazyNgram(ck, f"{prefix}ple.ple_embedding.ngram_embedding.")
                layer.ple.ple_embedding.ngram_embedding = lazy
            load_module(layer, ck, prefix, skip=("ngram_embedding.shard_",))
            kw = dict(position_embeddings=pos_emb, attention_mask=masks["indexed_attention"], conv_mask=conv_mask,
                      cache=None, ple_input_ids=ple_ids)
            hs[0] = layer(hs[0], **kw)
            orig = {n: p.data.clone() for n, p in layer.named_parameters()} if len(specs) > 1 else None
            for j, sp in enumerate(specs):
                if j > 0:
                    for n, p in layer.named_parameters():
                        p.data.copy_(orig[n])
                fake_quant_layer(layer, sp, i)
                if lazy is not None:
                    layer.ple.ple_embedding.ngram_embedding = (GGUFNgram(gguf_src(sp["gguf"])) if sp["gguf"]
                                                               else FQNgram(lazy, sp["ple"]))
                hs[j + 1] = layer(hs[j + 1], **kw)
                if lazy is not None:
                    layer.ple.ple_embedding.ngram_embedding = lazy
            model.layers[i] = nn.Identity()
            d = [((h - hs[0]).norm() / hs[0].norm()).item() for h in hs[1:]]
            print(f"layer {i:2d} rel-diff {' '.join(f'{x:.4f}' for x in d)}  t={time.time() - t0:.0f}s", flush=True)

        mixer = load_module(model.hyper_connection_mixer, ck, f"{LM}hyper_connection_mixer.")
        W = ck.get("lm_head.weight").float()
        half = slice(T // 2, T - 1)  # predict tokens in the second half
        ref_lp = torch.log_softmax(mixer(hs[0])[:, half] @ W.T, dim=-1)
        ref_top = ref_lp.argmax(-1)
        tgt = input_ids[:, T // 2 + 1:]
        ppl_ref = torch.exp(-ref_lp.gather(-1, tgt[..., None]).mean()).item()
        results = []
        Wcache = {}
        for j, sp in enumerate(specs):
            # mixer's down/up matrices are dense too
            mx = model.hyper_connection_mixer
            saved = {n: p.data.clone() for n, p in mx.named_parameters()}
            fake_quant_layer(mx, sp)
            hk = "gguf:" + sp["gguf"] if sp["gguf"] else sp["head"]
            if hk not in Wcache:
                if sp["gguf"]:
                    hw = gguf_src(sp["gguf"]).head(W)
                    Wcache[hk] = W if hw is None else hw
                else:
                    Wcache[hk] = fq(W, sp["head"])
            lp = torch.log_softmax(mx(hs[j + 1])[:, half] @ Wcache[hk].T, dim=-1)
            for n, p in mx.named_parameters():
                p.data.copy_(saved[n])
            kl = (ref_lp.exp() * (ref_lp - lp)).sum(-1).flatten()
            r = dict(spec=a.spec[j], kld_mean=kl.mean().item(), kld_p99=kl.quantile(0.99).item(),
                     top1=(lp.argmax(-1) == ref_top).float().mean().item() * 100,
                     ppl_ratio=torch.exp(-lp.gather(-1, tgt[..., None]).mean()).item() / ppl_ref)
            results.append(r)
            print(f"{r['spec']:50s} KLD {r['kld_mean']:.5f}  p99 {r['kld_p99']:.4f}  top1 {r['top1']:.2f}%  "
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


if __name__ == "__main__":
    main()
