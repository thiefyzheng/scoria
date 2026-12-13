#!/usr/bin/env python3
"""Per-expert importance matrix from the BF16 reference (scoria's own imatrix).

Runs the BF16 model layer by layer over a calibration text (as ref_kld.py does) and records, for every routed
expert, the mean square of its inputs: gate/up input [256, 2048] and down input [256, 512] per layer, plus the
number of routed tokens per expert. Output: a torch file {layer: {"gate": [E, 2048], "down": [E, 512], "n": [E]}}.

usage: ref_imatrix.py --text data/calibration_datav3.txt --chunks 32 --ctx 512 --out imatrix-scoria.pt
"""
import argparse, json, os, sys, time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "convert"))
from ref_forward import Ckpt, LazyNgram, load_module, LM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

WS = os.environ.get("SCORIA_WORKSPACE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STATS = {}


def experts_forward_with_stats(self, hidden_states, top_k_index, top_k_weights):
    st = STATS
    E = self.num_experts
    if "gate" not in st:
        dv = hidden_states.device
        st["gate"] = torch.zeros(E, self.hidden_dim, dtype=torch.float64, device=dv)
        st["down"] = torch.zeros(E, self.intermediate_dim, dtype=torch.float64, device=dv)
        st["n"] = torch.zeros(E, dtype=torch.int64, device=dv)
    final = torch.zeros_like(hidden_states)
    mask = torch.nn.functional.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = e[0]
        if e == E:
            continue
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        gate, up = nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        st["gate"][e] += x.double().pow(2).sum(0)
        st["down"][e] += h.double().pow(2).sum(0)
        st["n"][e] += x.shape[0]
        y = nn.functional.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"))
    ap.add_argument("--text", required=True)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--spread", action="store_true", help="chunks evenly spaced over the text")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=0, help="chunks per forward batch (0 = all at once)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    M.Qwen4MoeTextExperts.forward = experts_forward_with_stats

    cfg = Qwen4MoeTextConfig(**json.load(open(f"{a.model}/config.json"))["text_config"])
    cfg._attn_implementation = "eager"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"{a.model}/tokenizer-compat")
    ids_all = tok(open(a.text).read(), add_special_tokens=False)["input_ids"]
    T = a.ctx
    n = min(a.chunks, len(ids_all) // T)
    tot = len(ids_all) // T   # --spread: n chunks evenly spaced over the whole text, not the first n
    pick = [round(j * (tot - 1) / max(1, n - 1)) for j in range(n)] if a.spread else range(n)
    chunks = [ids_all[i * T:(i + 1) * T] for i in pick]
    print(f"{len(ids_all)} calibration tokens; using {n} x {T}", flush=True)
    ck = Ckpt(a.model)
    t0 = time.time()
    dev = torch.device(a.device)
    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config=cfg)
    bs = a.batch or len(chunks)
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    batches = []   # per batch: hidden state (CPU) + layer inputs (device)
    for b0 in range(0, len(chunks), bs):
        cb = chunks[b0:b0 + bs]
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
    out = {}
    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            layer = model.layers[i]
            prefix = f"{LM}layers.{i}."
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = LazyNgram(ck, f"{prefix}ple.ple_embedding.ngram_embedding.")
            load_module(layer, ck, prefix, skip=("ngram_embedding.shard_",))
            layer.to(dev)
            STATS.clear()
            for bt in batches:
                bt["h"] = layer(bt["h"].to(dev), **bt["kw"]).cpu()
            cnt = STATS["n"].clamp_min(1).double().unsqueeze(1)
            out[i] = {"gate": (STATS["gate"] / cnt).float().cpu(), "down": (STATS["down"] / cnt).float().cpu(),
                      "n": STATS["n"].cpu().clone()}
            model.layers[i] = nn.Identity()
            n_ = out[i]["n"]
            print(f"layer {i:2d}  experts unseen {int((n_ == 0).sum()):3d}  min/median tokens per expert "
                  f"{int(n_.min())}/{int(n_.median())}  t={time.time() - t0:.0f}s", flush=True)
            torch.save(out, a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
