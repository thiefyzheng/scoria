#!/usr/bin/env python3
"""Fixture for the QSA (indexed sparse attention) decode kernels, from real activations.

Runs the BF16 model (transformers modules, fp32) on T tokens of real text up to the target QSA layer, then that
layer's attention module on its real mixed input. Every prefill query follows the decode rule (causal complete
groups + its own tail), so the engine can replay the tokens one decode step at a time and be checked at each.

Dumps (float32 unless noted): q[T,8192] (q_proj out: per head 256 query + 256 gate) k[T,512] v[T,512]
idx[T,640] (index_qk_proj out) out[T,4096] (o_proj input = attn * sigmoid(gate)) sel[T,2051] int32 (selected KV
indices, -1 = none) + meta.json
"""
import argparse, json, os, sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import Ckpt, LazyNgram, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--text", default=os.path.join(WS, "data/wiki.test.raw"))
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=2600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    cfg._attn_implementation = "eager"
    assert cfg.layer_types[a.layer] != "linear_attention"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
    ids = tok(open(a.text).read()[:200000], add_special_tokens=False)["input_ids"][:a.tokens]
    T = len(ids)
    input_ids = torch.tensor([ids])
    ck = Ckpt(a.model)
    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)
    emb = ck.rows(f"{LM}embed_tokens.weight", ids).float().unsqueeze(0)
    pos = torch.arange(T).view(1, 1, -1).expand(4, 1, -1)[1:]
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
    masks = {"indexed_attention": create_compression_mask(**mk),
             "linear_attention": create_recurrent_attention_mask(**mk)}
    pos_emb = rotary(emb, pos)
    h = emb.repeat(1, 1, cfg.hc_count)
    cap = {}
    with torch.no_grad():
        for i in range(a.layer + 1):
            layer = model.layers[i]
            pre = f"{LM}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = LazyNgram(ck, f"{pre}ple.ple_embedding.ngram_embedding.")
            load_module(layer, ck, pre, skip=("ngram_embedding.shard_",))
            if i < a.layer:
                h = layer(h, position_embeddings=pos_emb, attention_mask=masks["indexed_attention"],
                          conv_mask=masks["linear_attention"], cache=None, ple_input_ids=input_ids)
                print(f"layer {i} done", flush=True)
                continue
            att = layer.self_attn
            hooks = []
            for n in ("q_proj", "k_proj", "v_proj"):
                hooks.append(getattr(att, n).register_forward_hook(
                    lambda m, i_, o, n=n: cap.__setitem__(n, o.detach().clone())))
            hooks.append(att.indexer.index_qk_proj.register_forward_hook(
                lambda m, i_, o: cap.__setitem__("idx", o.detach().clone())))
            hooks.append(att.indexer.register_forward_hook(lambda m, i_, o: cap.__setitem__("sel", o.detach().clone())))
            hooks.append(att.o_proj.register_forward_hook(lambda m, i_, o: cap.__setitem__("out", i_[0].detach().clone())))
            x, _, _ = layer.attn_hyper_connection(h)
            att(x, pos_emb, attention_mask=masks["indexed_attention"], cache=None)
    os.makedirs(a.out, exist_ok=True)
    meta = {"layer": a.layer, "tokens": T}
    for k, n in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("idx", "idx"), ("out", "out")):
        v = cap[n][0].float().contiguous()
        v.numpy().tofile(f"{a.out}/{k}.bin")
        meta[k] = list(v.shape)
    sel = cap["sel"][0].to(torch.int32).contiguous()
    sel.numpy().tofile(f"{a.out}/sel.bin")
    meta["sel"] = list(sel.shape)
    # rope tables the engine must reproduce: cos/sin [T, 64]
    cos, sin = pos_emb
    cos[0].float().numpy().tofile(f"{a.out}/cos.bin")
    sin[0].float().numpy().tofile(f"{a.out}/sin.bin")
    meta["cos"] = list(cos[0].shape)
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print(json.dumps(meta))
    s = sel[-1]
    print("last query: selected", int((s >= 0).sum()), "of", T, "; sample", s[:8].tolist(), s[-4:].tolist())


if __name__ == "__main__":
    main()
