#!/usr/bin/env python3
"""Fixture for the hc kernels: transformers' Qwen4MoeTextGatedResidual (BF16 weights, fp32) on a hyper input.
The hyper input is the real residual entering --layer for the first token of a wiki sample (layers run on CPU).
Dumps res[8192] mixed[2048] inject[4] (= 2 sigmoid(.)) + meta.json."""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import Ckpt, LazyNgram, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--which", default="attn", choices=["attn", "mlp"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    cfg._attn_implementation = "eager"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
    ids = tok("The quick brown fox jumps over the lazy dog because it", add_special_tokens=False)["input_ids"]
    T = len(ids)
    ck = Ckpt(a.model)
    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)
    emb = ck.rows(f"{LM}embed_tokens.weight", ids).float().unsqueeze(0)
    pos = torch.arange(T).view(1, 1, -1).expand(4, 1, -1)[1:]
    mk = {"config": cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
    masks = {"indexed_attention": create_compression_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    pe = rotary(emb, pos)
    h = emb.repeat(1, 1, cfg.hc_count)
    with torch.no_grad():
        for i in range(a.layer + 1):
            layer = model.layers[i]
            pre = f"{LM}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = LazyNgram(ck, f"{pre}ple.ple_embedding.ngram_embedding.")
            load_module(layer, ck, pre, skip=("ngram_embedding.shard_",))
            if i < a.layer:
                h = layer(h, position_embeddings=pe, attention_mask=masks["indexed_attention"],
                          conv_mask=masks["linear_attention"], cache=None, ple_input_ids=torch.tensor([ids]))
        hcm = layer.attn_hyper_connection if a.which == "attn" else layer.mlp_hyper_connection
        res = h[0, -1]
        mixed, _, inj = hcm(res)
    os.makedirs(a.out, exist_ok=True)
    res.float().numpy().tofile(f"{a.out}/res.bin")
    mixed.float().numpy().tofile(f"{a.out}/mixed.bin")
    inj.float().numpy().tofile(f"{a.out}/inject.bin")
    json.dump({"layer": a.layer, "which": a.which}, open(f"{a.out}/meta.json", "w"))
    print("res rms %.3f mixed rms %.4f inject %s" % (res.pow(2).mean().sqrt(), mixed.pow(2).mean().sqrt(), inj.tolist()))


if __name__ == "__main__":
    main()
