#!/usr/bin/env python3
"""Fixture for the GDN decode-step kernels: run transformers' Qwen4MoeTextGatedDeltaNet (BF16 weights, fp32 compute)
on a prefill of P tokens, then one cached decode token, and dump that token's projections, the states before and
after, and the normed+gated output (the input of out_proj).

Files (float32 little-endian, torch layouts): qkv[8192] z[4096] a[32] b[32] conv_before[8192,3] conv_after[8192,3]
rec_before[32,128(dk),128(dv)] rec_after[...] core[4096] (+ meta.json)
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_forward import Ckpt, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.cache_utils import DynamicCache
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--prefill", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    assert cfg.layer_types[a.layer] == "linear_attention"
    ck = Ckpt(a.model)
    with torch.device("meta"):
        mod = M.Qwen4MoeTextGatedDeltaNet(cfg, a.layer)
    load_module(mod, ck, f"{LM}layers.{a.layer}.linear_attn.")
    torch.manual_seed(0)
    x = torch.randn(1, a.prefill + 1, cfg.hidden_size)
    cache = DynamicCache(config=cfg)
    cap = {}
    hooks = [getattr(mod, n).register_forward_hook(lambda m, i, o, n=n: cap.__setitem__(n, o.detach().clone()))
             for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")]
    hooks.append(mod.out_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("core", i[0].detach().clone())))
    with torch.no_grad():
        mod(x[:, :a.prefill], cache=cache)
        conv_b = cache.get_conv_state(a.layer).clone()
        rec_b = cache.get_recurrent_state(a.layer).clone()
        mod(x[:, a.prefill:], cache=cache)
        conv_a = cache.get_conv_state(a.layer).clone()
        rec_a = cache.get_recurrent_state(a.layer).clone()
    os.makedirs(a.out, exist_ok=True)
    arrs = {"qkv": cap["in_proj_qkv"], "z": cap["in_proj_z"], "a": cap["in_proj_a"], "b": cap["in_proj_b"],
            "conv_before": conv_b, "conv_after": conv_a, "rec_before": rec_b, "rec_after": rec_a, "core": cap["core"]}
    meta = {"layer": a.layer, "prefill": a.prefill}
    for k, v in arrs.items():
        v = v.float().contiguous()
        v.numpy().tofile(f"{a.out}/{k}.bin")
        meta[k] = list(v.shape)
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print(json.dumps(meta))
    print("rec |before| %.3f |after| %.3f  core rms %.4f" % (rec_b.norm(), rec_a.norm(), cap["core"].pow(2).mean().sqrt()))


if __name__ == "__main__":
    main()
