#!/usr/bin/env python3
"""BF16 safetensors (Qwen4-35B-A3B) -> .scoria pack (FORMAT.md). Plain round-to-nearest for now.

usage: convert.py --model DIR --out model.scoria [--layers N] [--no-ple] [--no-vision] [--no-mtp]

Two passes: plan (shapes only -> offsets -> header), then stream each tensor: read BF16, encode, write at its offset.
Per tensor it logs the relative RMS error of the encoding (into the header too, as "rel_err").
"""
import argparse, json, os, re, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoria_pack as SP

LM = "model.language_model."

# dense matrices that go to int8 rows (by name suffix)
I8 = re.compile(r"(q_proj|k_proj|v_proj|o_proj|index_qk_proj|in_proj_qkv|in_proj_z|out_proj|"
                r"shared_expert\.(gate|up|down)_proj|input_mix_weight_up|key_proj|value_proj|"
                r"fc_embedding|fc_hidden)\.weight$")
KEEP_BF16 = re.compile(r"(in_proj_a|in_proj_b|mlp\.gate|shared_expert_gate)\.weight$")  # tiny, precision-sensitive


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def f(self, name):
        fn = self.map[name]
        if fn not in self.h:
            self.h[fn] = safe_open(f"{self.d}/{fn}", "pt")
        return self.h[fn]

    def shape(self, name):
        return list(self.f(name).get_slice(name).get_shape())

    def get(self, name):
        return self.f(name).get_tensor(name)


def plan(ck, a):
    """-> list of entries: {name, enc, shape, res, src: [checkpoint names], how}"""
    out = []
    names = list(ck.map)
    n_layers = a.layers

    def keep(k):
        if k.startswith("model.visual."):
            return a.vision
        if k.startswith("mtp."):
            return a.mtp
        m = re.match(re.escape(LM) + r"layers\.(\d+)\.", k)
        if m and n_layers is not None and int(m.group(1)) >= n_layers:
            return False
        return True

    names = [k for k in names if keep(k)]
    done = set()
    for k in sorted(names, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]):
        if k in done:
            continue
        short = k[len(LM):] if k.startswith(LM) else k
        shp = ck.shape(k)
        if ".ngram_embedding.shard_" in k:
            pre = k.split("shard_")[0]
            shards = sorted([x for x in names if x.startswith(pre + "shard_")],
                            key=lambda s: int(s.split("shard_")[1].split(".")[0]))
            done.update(shards)
            if not a.ple:
                continue
            rows = sum(ck.shape(s)[0] for s in shards)
            out.append(dict(name=short.split("ngram_embedding.")[0] + "table", enc="q8_0",
                            shape=[rows, shp[1]], res="host", src=shards, how="concat"))
            continue
        if k.endswith("input_mix_weight_down.weight") and "hyper_connection_mixer" not in k:
            inj = k.replace("input_mix_weight_down", "block_inject_weight")
            done.update([k, inj])
            n = shp[0] + ck.shape(inj)[0]
            out.append(dict(name=short.replace("input_mix_weight_down.weight", "down_inject"), enc=a.dense_t,
                            shape=[n, shp[1]], res="gpu", src=[k, inj], how="cat0"))
            continue
        done.add(k)
        if k.startswith("model.visual."):
            enc, res = ("bf16" if len(shp) > 1 else "f32"), "host"
        elif k == f"{LM}embed_tokens.weight":
            enc, res = "bf16", "host"
        elif k == "lm_head.weight":
            enc, res = a.dense, "gpu"
        elif k.endswith("experts.gate_up_proj") and a.expert_gate != a.expert_up:
            # different formats for gate and up: two tensors, rows [0, F) and [F, 2F) of each expert
            f = shp[1] // 2
            for part, enc_p, lo in (("gate_proj", a.expert_gate, 0), ("up_proj", a.expert_up, f)):
                out.append(dict(name=short.replace("gate_up_proj", part), enc=enc_p, shape=[shp[0], f, shp[2]],
                                res="gpu", src=[k], how="rows1", lo=lo, hi=lo + f))
            continue
        elif k.endswith("experts.gate_up_proj"):
            enc, res = a.expert_gate, "gpu"
        elif k.endswith("experts.down_proj"):
            enc, res = a.expert_down, "gpu"
        elif k.endswith("hyper_connection_mixer.input_mix_weight_down.weight"):
            enc, res = a.dense_t, "gpu"
        elif I8.search(k):
            enc, res = a.dense, "gpu"
        elif k.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            enc, res = "i64", "host"
        elif KEEP_BF16.search(k):
            enc, res = "bf16", "gpu"
        elif len(shp) >= 2 and np.prod(shp) > 65536:
            raise RuntimeError(f"no rule for large tensor {k} {shp}")
        else:  # norms, A_log, dt_bias, conv1d weights, small things
            enc, res = "f32", "gpu"
        out.append(dict(name=short, enc=enc, shape=shp, res=res, src=[k], how="one"))
    return out


def load(ck, e):
    if e["how"] == "one":
        return ck.get(e["src"][0])
    if e["how"] == "cat0":
        return torch.cat([ck.get(s) for s in e["src"]], dim=0)
    if e["how"] == "rows1":   # slice along dim 1 (experts' gate / up halves)
        return ck.get(e["src"][0])[:, e["lo"]:e["hi"]].contiguous()
    raise ValueError(e["how"])


def rel_err(w, enc, parts, shape):
    if not SP.is_quant(enc):
        return None
    if w.numel() > 64 * 2**20:  # sample rows of big tensors
        idx = torch.linspace(0, w.reshape(-1, shape[-1]).shape[0] - 1, 4096).long()
        w2 = w.reshape(-1, shape[-1])[idx].float()
        d2 = SP.decode(parts, enc, shape).reshape(-1, shape[-1])[idx]
    else:
        w2, d2 = w.float().reshape(-1), SP.decode(parts, enc, shape).reshape(-1)
    return float((w2 - d2).pow(2).mean().sqrt() / w2.pow(2).mean().sqrt().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/weizhenghuang/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=None, help="only the first N decoder layers (test packs)")
    ap.add_argument("--experts", default="q4g32", help="default for --expert-gate/--expert-up/--expert-down")
    ap.add_argument("--expert-gate", default=None, help="q4g32 | q5g64")
    ap.add_argument("--expert-up", default=None)
    ap.add_argument("--expert-down", default=None)
    ap.add_argument("--dense", default="i8g64", help="i8g{32,64,128} or i8row")
    ap.add_argument("--no-ple", dest="ple", action="store_false")
    ap.add_argument("--no-vision", dest="vision", action="store_false")
    ap.add_argument("--no-mtp", dest="mtp", action="store_false")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.dense_t = a.dense + "_t"
    a.expert_gate = a.expert_gate or a.experts
    a.expert_up = a.expert_up or a.experts
    a.expert_down = a.expert_down or a.experts
    t0 = time.time()
    ck = Ckpt(a.model)
    entries = plan(ck, a)

    off = 0
    for e in entries:
        e["parts"] = {}
        for p, n in SP.part_sizes(e["enc"], e["shape"]).items():
            e["parts"][p] = [off, n]
            off = SP.align(off + n)
    total = off
    cfg = json.load(open(f"{a.model}/config.json"))
    tok = open(f"{a.model}/tokenizer-compat/tokenizer.json", "rb").read() \
        if os.path.exists(f"{a.model}/tokenizer-compat/tokenizer.json") else None
    if tok is not None:
        entries.append(dict(name="tokenizer.json", enc="bytes", shape=[len(tok)], res="host", src=[], how="blob",
                            parts={"data": [total, len(tok)]}))
        total = SP.align(total + len(tok))

    def header_bytes(es):
        h = {"version": 1, "config": cfg,
             "converter": {"source": os.path.abspath(a.model), "experts": a.experts, "expert_gate": a.expert_gate, "expert_up": a.expert_up,
                           "expert_down": a.expert_down, "dense": a.dense,
                           "ple": "q8_0" if a.ple else None, "rounding": "rtn", "layers": a.layers},
             "tensors": [{k: v for k, v in e.items() if k not in ("src", "how", "lo", "hi")} for e in es]}
        return json.dumps(h, separators=(",", ":")).encode()

    # rel_err values are filled in after writing, so reserve header room generously
    hb = header_bytes(entries)
    reserve = len(hb) + 64 * len(entries) + 4096
    data_start = SP.align(SP.PREFIX.size + reserve, SP.DATA_ALIGN)
    sz = {r: sum(sum(n for _, n in e["parts"].values()) for e in entries if e["res"] == r) for r in ("gpu", "host")}
    print(f"{len(entries)} tensors; gpu {sz['gpu'] / 2**30:.2f} GiB, host {sz['host'] / 2**30:.2f} GiB; "
          f"file {(data_start + total) / 2**30:.2f} GiB", flush=True)

    tmp = a.out + ".tmp"
    with open(tmp, "wb") as f:
        f.truncate(data_start + total)
        for i, e in enumerate(entries):
            t1 = time.time()
            if e["how"] == "blob":
                f.seek(data_start + e["parts"]["data"][0]); f.write(tok)
                continue
            if e["how"] == "concat":  # PLE table, shard by shard
                base = e["parts"]["data"][0]
                pos = 0
                errs = []
                for j, s in enumerate(e["src"]):
                    w = ck.get(s)
                    p = SP.encode(w, "q8_0")
                    b = SP.as_bytes(p["data"])
                    f.seek(data_start + base + pos); f.write(b.tobytes())
                    pos += len(b)
                    if j % 16 == 0:
                        errs.append(rel_err(w, "q8_0", p, list(w.shape)))
                assert pos == e["parts"]["data"][1], (pos, e["parts"]["data"][1])
                e["rel_err"] = float(np.mean(errs))
            else:
                w = load(ck, e)
                assert list(w.shape) == e["shape"], (e["name"], w.shape, e["shape"])
                p = SP.encode(w, e["enc"])
                for pn, (po, pnb) in e["parts"].items():
                    b = SP.as_bytes(p[pn])
                    assert b.nbytes == pnb, (e["name"], pn, b.nbytes, pnb)
                    f.seek(data_start + po); f.write(b.tobytes())
                r = rel_err(w, e["enc"], p, e["shape"])
                if r is not None:
                    e["rel_err"] = round(r, 6)
            dt = time.time() - t1
            if dt > 1 or e["enc"] in ("q4g32", "q5g64", "q8_0") or i % 50 == 0:
                print(f"[{i + 1}/{len(entries)}] {e['name']} {e['enc']} {e['shape']} "
                      f"err={e.get('rel_err')} {dt:.1f}s (t={time.time() - t0:.0f}s)", flush=True)
        hb = header_bytes(entries)
        assert SP.PREFIX.size + len(hb) <= data_start, "header reserve too small"
        f.seek(0)
        f.write(SP.PREFIX.pack(SP.MAGIC, len(hb), data_start))
        f.write(hb)
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({(data_start + total) / 2**30:.2f} GiB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
