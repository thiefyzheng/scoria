#!/usr/bin/env python3
"""BF16-weight reference forward for Qwen4-35B-A3B (qwen4_moe text model), layer by layer, on the CPU.

Uses transformers' own Qwen4MoeText modules (the canonical implementation). The model is built on the meta device;
each decoder layer's weights are loaded from the safetensors just before it runs (fp32 compute) and dropped after,
so peak RAM is a few GB. The 20.5B-row n-gram table is never materialized: its nn.Embedding is replaced by a lazy
gather over the checkpoint's 128 row shards.

Outputs (npz): input ids, the hc-wide residual after every layer, final hidden state, and logits.

usage: ref_forward.py --prompt "The capital of France is" --out ref.npz [--model DIR] [--layers N]
"""
import argparse, json, time
import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
import os
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data

LM = "model.language_model."


class Ckpt:
    """Lazy access to tensors spread over safetensors shards."""

    def __init__(self, d):
        self.d = d
        self.map = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def _f(self, name):
        f = self.map[name]
        if f not in self.h:
            self.h[f] = safe_open(f"{self.d}/{f}", "pt")
        return self.h[f]

    def get(self, name):
        return self._f(name).get_tensor(name)

    def rows(self, name, idx):
        sl = self._f(name).get_slice(name)
        return torch.stack([sl[int(i):int(i) + 1][0] for i in idx])

    def shape(self, name):
        return self._f(name).get_slice(name).get_shape()

    def prefixed(self, prefix):
        return [k for k in self.map if k.startswith(prefix)]


class LazyNgram(nn.Module):
    """Stands in for ngram_embedding: gathers rows from the checkpoint's shard_N tensors."""

    def __init__(self, ck, prefix):
        super().__init__()
        self.ck, self.prefix = ck, prefix
        self.n_shards = len([k for k in ck.prefixed(prefix) if ".shard_" in k])
        self.rows_per_shard = ck.shape(f"{prefix}shard_0.weight")[0]
        self.register_buffer("weight", torch.zeros(1), persistent=False)  # the caller reads .weight.device

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = []
        for r in flat.tolist():
            s, o = divmod(r, self.rows_per_shard)
            out.append(self.ck.rows(f"{self.prefix}shard_{s}.weight", [o])[0])
        return torch.stack(out).float().reshape(*ids.shape, -1).to(self.weight.device)


def load_module(mod, ck, prefix, skip=()):
    sd = {}
    for k in ck.prefixed(prefix):
        rel = k[len(prefix):]
        if any(s in rel for s in skip):
            continue
        t = ck.get(k)
        sd[rel] = t.float() if t.is_floating_point() else t
    missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
    still_meta = [n for n, t in list(mod.named_parameters()) + list(mod.named_buffers()) if t.is_meta]
    if unexpected or still_meta:
        raise RuntimeError(f"{prefix}: unexpected={unexpected[:5]} still_meta={still_meta[:8]}")
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--ids", default=None, help="comma-separated token ids instead of --prompt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=None, help="stop after N layers (debug)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fq", default=None, help="fake-quantize weights like the pack, e.g. experts=q4g32,dense=i8g64,ple=q8_0")
    a = ap.parse_args()
    spec = None
    if a.fq:
        import ref_kld as RK
        spec = RK.parse_spec(a.fq)
    torch.set_num_threads(a.threads)

    cfg_all = json.load(open(f"{a.model}/config.json"))
    cfg = Qwen4MoeTextConfig(**cfg_all["text_config"])
    cfg._attn_implementation = "eager"
    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
        ids = tok(a.prompt, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([ids])
    T = input_ids.shape[1]
    ck = Ckpt(a.model)
    t0 = time.time()

    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)  # buffers computed on the CPU

    # forward, following Qwen4MoeTextModel.forward (no cache, no padding)
    embeds = ck.rows(f"{LM}embed_tokens.weight", ids).float().unsqueeze(0)
    position_ids = torch.arange(T).view(1, 1, -1).expand(4, 1, -1)[1:]
    mask_kwargs = {"config": cfg, "inputs_embeds": embeds, "attention_mask": None, "cache": None}
    masks = {"indexed_attention": create_compression_mask(**mask_kwargs),
             "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}
    conv_mask = masks["linear_attention"]
    ple_ids = input_ids
    if cfg.ple_layer_ids and conv_mask is not None:
        eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        ple_ids = torch.where(conv_mask.bool(), input_ids, eos)

    h = embeds
    pos_emb = rotary(h, position_ids)
    h = h.repeat(1, 1, cfg.hc_count)
    per_layer = []
    n_layers = a.layers or cfg.num_hidden_layers
    with torch.no_grad():
        for i in range(n_layers):
            layer = model.layers[i]
            prefix = f"{LM}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = LazyNgram(ck, f"{prefix}ple.ple_embedding.ngram_embedding.")
            load_module(layer, ck, prefix, skip=("ngram_embedding.shard_",))
            if spec:
                RK.fake_quant_layer(layer, spec, i)
                if layer.ple is not None:
                    layer.ple.ple_embedding.ngram_embedding = RK.FQNgram(layer.ple.ple_embedding.ngram_embedding, spec["ple"])
            h = layer(h, position_embeddings=pos_emb, attention_mask=masks["indexed_attention"],
                      conv_mask=conv_mask, cache=None, ple_input_ids=ple_ids)
            per_layer.append(h[0].numpy().copy())
            model.layers[i] = nn.Identity()  # drop the weights
            print(f"layer {i:2d} {cfg.layer_types[i]:17s} |h|={h.norm().item():9.3f}  t={time.time() - t0:6.1f}s",
                  flush=True)
        res = {"ids": np.array(ids), "per_layer": np.stack(per_layer)}
        if n_layers == cfg.num_hidden_layers:
            mixer = load_module(model.hyper_connection_mixer, ck, f"{LM}hyper_connection_mixer.")
            if spec:
                RK.fake_quant_layer(mixer, spec)
            final = mixer(h)
            W = ck.get("lm_head.weight").float()
            if spec:
                W = RK.fq(W, spec["head"])
            logits = final[0] @ W.T
            res.update(final=final[0].numpy(), logits=logits.numpy())
            top = torch.topk(logits[-1], 5)
            print("last-position top-5:", list(zip(top.indices.tolist(), [round(v, 3) for v in top.values.tolist()])))
            if not a.ids:
                print("decoded:", [tok.decode([t]) for t in top.indices.tolist()])
    np.savez_compressed(a.out, **res)
    print(f"wrote {a.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
