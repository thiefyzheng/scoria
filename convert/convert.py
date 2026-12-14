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
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data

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
            f16 = a.hc_down == "f16"   # f16: kept on the host, transposed into the GPU layout at load
            out.append(dict(name=short.replace("input_mix_weight_down.weight", "down_inject"),
                            enc="f16" if f16 else a.dense_t, shape=[n, shp[1]], res="host" if f16 else "gpu",
                            src=[k, inj], how="cat0"))
            continue
        done.add(k)
        if k.startswith("model.visual."):
            enc, res = ("bf16" if len(shp) > 1 else "f32"), "host"
        elif k == f"{LM}embed_tokens.weight":
            enc, res = "bf16", "host"
        elif k == "lm_head.weight":
            enc, res = a.head_enc, "gpu"
        elif a.experts_gguf and k.endswith(("experts.gate_up_proj", "experts.down_proj")):
            # routed experts from a llama.cpp GGUF's K-quant blocks (repacked, values unchanged)
            m = re.match(re.escape(LM) + r"layers\.(\d+)\.", k)
            bid = int(m.group(1)) if m else ck_layers(a)   # the MTP layer is blk.<n_layers> in the GGUF
            parts = (("gate_proj", "gate"), ("up_proj", "up")) if k.endswith("gate_up_proj") else (("down_proj", "down"),)
            for part, gn in parts:
                gname = f"blk.{bid}.ffn_{gn}_exps.weight"
                gt = a.gguf_t[gname]
                enc = {"Q4_K": "q4k", "Q5_K": "q5k", "Q6_K": "q6k"}.get(gt.tensor_type.name)
                if enc is None:
                    raise RuntimeError(f"{gname}: {gt.tensor_type.name} experts are not supported (Q4_K / Q5_K / Q6_K)")
                n_rows, kk = (shp[1] // 2, shp[2]) if gn != "down" else (shp[1], shp[2])
                out.append(dict(name=short.replace("gate_up_proj", part) if gn != "down" else short, enc=enc,
                                shape=[shp[0], n_rows, kk], res="gpu", src=[gname], how="gguf"))
            continue
        elif a.experts_kq and k.endswith(("experts.gate_up_proj", "experts.down_proj")):
            # routed experts as K-quant blocks: GPTQ-rounded (ref_gptq.py --fmt kq, "<T>g") or llama.cpp's own
            # quantizer with our imatrix ("<T>w"); per projection and per layer (A@0-15+B@16-39)
            m = re.match(re.escape(LM) + r"layers\.(\d+)\.", k)
            li = int(m.group(1)) if m else None   # None: the MTP layer
            parts = (("gate_proj", "gate"), ("up_proj", "up")) if k.endswith("gate_up_proj") else (("down_proj", "down"),)
            for part, gn in parts:
                rec = kq_recipe(a.experts_kq[gn], li)
                enc = KQ_ENC[kq_split(rec)[0]]
                n_rows = shp[1] // 2 if gn != "down" else shp[1]
                lo = (shp[1] // 2 if gn == "up" else 0) if gn != "down" else 0
                out.append(dict(name=short.replace("gate_up_proj", part) if gn != "down" else short, enc=enc,
                                shape=[shp[0], n_rows, shp[2]], res="gpu", src=[k], how="kq", kq=rec, layer=li,
                                part=gn, lo=lo, hi=lo + n_rows))
            continue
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
        elif k.endswith("input_mix_weight_up.weight") and a.hc_up != "dense" and hc_up_here(a.hc_up, k):
            enc, res = "f16", "gpu"   # the hc up weights: the most quantization-sensitive dense tensors
        elif k.endswith("hyper_connection_mixer.input_mix_weight_down.weight"):
            enc, res = ("f16", "host") if a.hc_down == "f16" else (a.dense_t, "gpu")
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


def ck_layers(a):
    return a.n_layers


KQ_ENC = {"Q4_K": "q4k", "Q5_K": "q5k", "Q6_K": "q6k", "IQ5_K": "iq5k", "IQ5_KS": "iq5ks"}


def kq_split(rec):
    """"Q5_Kg" -> ("Q5_K", "g"), "IQ5_KSw" -> ("IQ5_KS", "w")"""
    m = re.fullmatch(r"(Q[456]_K|IQ5_KS?)([gw]?)", rec)
    if not m:
        raise ValueError(f"bad expert recipe entry {rec!r}")
    return m.group(1), m.group(2)


def _kq_range(rng):
    """"5" -> (5, 5), "0-19" -> (0, 19)"""
    lo, _, hi = rng.partition("-")
    return int(lo), int(hi or lo)


def kq_recipe(spec, li):
    """"A@0-15+B@16-39" -> the entry for layer li. The MTP layer (li None): an "X@mtp" entry if there is one, else the
    last entry's type; no imatrix either way (it sees no calibration tokens). kq_check() validates the spec first"""
    parts = spec.split("+")
    if li is None:
        mtp = [p.split("@")[0] for p in parts if p.endswith("@mtp")]
        return kq_split(mtp[0] if mtp else parts[-1].split("@")[0])[0]
    rest = [p for p in parts if "@" not in p]   # an entry without a range covers the layers no range names
    for p in parts:
        if "@" not in p or p.endswith("@mtp"):
            continue
        e, rng = p.split("@")
        lo, hi = _kq_range(rng)
        if lo <= li <= hi:
            return e
    if rest:
        return rest[0]
    raise ValueError(f"recipe {spec} does not cover layer {li}")


# gate/up K-quant pairs the engine has kernels for (moe2::gu_fmt)
KQ_GU_PAIRS = {("Q4_K", "Q4_K"), ("Q5_K", "Q5_K"), ("Q6_K", "Q6_K"), ("Q5_K", "Q4_K"), ("Q4_K", "Q5_K"),
               ("IQ5_KS", "IQ5_KS"), ("IQ5_K", "IQ5_K"), ("IQ5_K", "IQ5_KS")}


def kq_check(a):
    """Validate --experts-kq before any work: every decoder layer covered exactly once, sane ranges, supported types
    and gate/up pairs, and the inputs that <T>w / <T>g entries need. Returns an error message or None"""
    kq = a.experts_kq
    if set(kq) != {"gate", "up", "down"}:
        return f"--experts-kq needs exactly gate=, up= and down= (got {sorted(kq)})"
    per = {}
    for part, spec in kq.items():
        per[part] = [None] * a.n_layers
        mtp, rest = 0, []
        for p in spec.split("+"):
            e, at, rng = p.partition("@")
            try:
                fmt, kind = kq_split(e)
            except ValueError as ex:
                return f"--experts-kq {part}: {ex}"
            if rng == "mtp":
                mtp += 1
                if kind:
                    return f"--experts-kq {part}: {p}: the MTP layer has no calibration data, use plain {fmt}@mtp"
                continue
            if kind == "w" and not a.imatrix:
                return f"--experts-kq {part}: {e} needs --imatrix"
            if kind == "g" and not a.gptq_dir:
                return f"--experts-kq {part}: {e} needs --gptq-dir"
            if not at:
                rest.append(p)
                continue
            else:
                try:
                    lo, hi = _kq_range(rng)
                except ValueError:
                    return f"--experts-kq {part}: bad layer range in {p!r} (A-B, A or mtp)"
                if not 0 <= lo <= hi < a.n_layers:
                    return f"--experts-kq {part}: {p!r}: range must satisfy 0 <= A <= B < {a.n_layers}"
            for li in range(lo, hi + 1):
                if per[part][li] is not None:
                    return f"--experts-kq {part}: layer {li} is covered by both {per[part][li]!r} and {p!r}"
                per[part][li] = p
        if mtp > 1 or len(rest) > 1:
            return f"--experts-kq {part}: more than one @mtp entry or entry without a layer range"
        for li in range(a.n_layers):
            if per[part][li] is None and rest:
                per[part][li] = rest[0]
        miss = [li for li, v in enumerate(per[part]) if v is None]
        if miss:
            return f"--experts-kq {part}: layers {miss} are not covered"
    for li in list(range(a.n_layers)) + [None]:
        g = kq_split(kq_recipe(kq["gate"], li))[0]
        u = kq_split(kq_recipe(kq["up"], li))[0]
        if (g, u) not in KQ_GU_PAIRS:
            return f"--experts-kq: gate {g} / up {u} (layer {'mtp' if li is None else li}) has no engine kernel"
    return None


_kq_files = {}


def kq_blocks(a, ck, e):
    """K-quant block bytes [E * rows, nb * block] for a how="kq" entry"""
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
    fmt, kind = kq_split(e["kq"])
    if kind == "g":
        if e["layer"] not in _kq_files:
            _kq_files.clear()
            _kq_files[e["layer"]] = torch.load(os.path.join(a.gptq_dir, f"L{e['layer']}.pt"))["kq"]
        b = _kq_files[e["layer"]][f"{e['part']}/{fmt}"]
        assert list(b.shape[:2]) == e["shape"][:2], (e["name"], b.shape, e["shape"])
        return b.reshape(b.shape[0] * b.shape[1], -1).numpy()
    import ggml_q
    w = ck.get(e["src"][0])[:, e["lo"]:e["hi"]].float()
    imp = None
    if kind == "w":
        im = torch.load(a.imatrix) if not hasattr(a, "_im") else a._im
        a._im = im
        key = "down" if e["part"] == "down" else "gate"
        li = e["layer"]
        imp = im[li][key].clone()
        seen = im[li]["n"] > 0
        if (~seen).any():
            imp[~seen] = imp[seen].mean(0) if seen.any() else 1.0
    if fmt.startswith("IQ"):   # ik_llama.cpp's quantizer, in a torch-free subprocess (ref/ik_q.py)
        import ik_q
        os.environ.setdefault("SCORIA_TMP", os.path.join(os.path.dirname(os.path.abspath(a.out)), "tmp"))
        os.makedirs(os.environ["SCORIA_TMP"], exist_ok=True)
        raw = ik_q.qraw(w, fmt, imp, threads=a.threads)
        return raw.reshape(raw.shape[0] * raw.shape[1], -1)
    ggml_q.lib()
    x = w.numpy()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.threads) as ex:   # ggml_quantize_chunk releases the GIL
        rows = list(ex.map(lambda i: ggml_q._quant(fmt, np.ascontiguousarray(x[i]),
                                                   None if imp is None else np.ascontiguousarray(imp[i].float().numpy())),
                           range(x.shape[0])))
    return np.stack(rows).reshape(x.shape[0] * x.shape[1], -1)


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


def hc_up_here(spec, name):
    """--hc-up f16 / f16@A-B: whether tensor `name` gets f16 (the final mixer and MTP count as the last layer)"""
    if spec == "f16":
        return True
    m = re.fullmatch(r"f16@(\d+)-(\d+)", spec)
    if not m:
        raise SystemExit(f"--hc-up {spec}: expected dense, f16 or f16@A-B")
    li = re.search(r"(?<!mtp\.)layers\.(\d+)\.", name)
    layer = int(li.group(1)) if li and not name.startswith("mtp.") else 10 ** 6
    return int(m.group(1)) <= layer <= int(m.group(2))


def main():
    ap = argparse.ArgumentParser(
        description="Convert a BF16 Hugging Face Qwen4 safetensors checkpoint into a .scoria pack.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model", default=os.path.join(WS, "Qwen4-35B-A3B"),
                    help="path to source BF16 safetensors checkpoint directory")
    ap.add_argument("--out", required=True, help="output .scoria pack file path")
    ap.add_argument("--profile", default=None, choices=["iq5", "q5-stream", "q5k-max"],
                    help="quality/VRAM preset: iq5 (default pack: IQ5_KS/IQ5_K experts with --imatrix, f16 hc up in "
                         "layers 0-9, q6g32 lm_head, Q4_K MTP experts), q5-stream (all-q5g64 5.25 bpw + i8g64 dense) "
                         "or q5k-max (Q5_K experts via --experts-gguf + i8g64 dense)")
    ap.add_argument("--layers", type=int, default=None, help="only convert the first N decoder layers (for test packs)")
    ap.add_argument("--experts", default="q4g32", help="default quantization for --expert-gate/--expert-up/--expert-down")
    ap.add_argument("--expert-gate", default=None, help="quantization for routed expert gate_proj (q4g32 | q5g64)")
    ap.add_argument("--expert-up", default=None, help="quantization for routed expert up_proj (q4g32 | q5g64)")
    ap.add_argument("--expert-down", default=None, help="quantization for routed expert down_proj (q4g32 | q5g64)")
    ap.add_argument("--experts-gguf", default=None,
                    help="take the routed experts (Q4_K/Q5_K/Q6_K) from this llama.cpp GGUF (first shard)")
    ap.add_argument("--experts-kq", default=None,
                    help="routed experts as K-quant blocks, e.g. gate=Q5_Kg,up=Q4_Kg,down=Q5_Kg@0-19+Q6_Kw@20-39 "
                         "(<T>g: GPTQ blocks from --gptq-dir; <T>w: llama.cpp quantizer with --imatrix; <T>: no imatrix)")
    ap.add_argument("--hc-up", default=None,
                    help="hyper-connection input_mix_weight_up: dense (as --dense), f16 (every layer; lossless for the bf16 "
                         "checkpoint; -10%% KLD on code for +0.16 GiB), or f16@A-B (layers A..B only; f16@0-9 has all of "
                         "the gain for a quarter of the bytes); default dense, f16@0-9 with --profile iq5")
    ap.add_argument("--hc-down", default="dense", choices=["dense", "f16"],
                    help="hyper-connection input_mix_weight_down (+ block_inject): as --dense, or f16")
    ap.add_argument("--gptq-dir", default=None, help="ref_gptq.py --fmt kq output directory")
    ap.add_argument("--imatrix", default=None, help="scoria .pt imatrix (ref_imatrix.py) for <T>w experts")
    ap.add_argument("--dense", default=None,
                    help="dense matrix quantization (i8g32, i8g64, i8g128, or i8row); default i8g64")
    ap.add_argument("--head-enc", default=None, choices=["i8g64", "q6g32"],
                    help="quantization for lm_head.weight (defaults to --dense)")
    ap.add_argument("--no-ple", dest="ple", action="store_false", help="omit per-layer n-gram embedding (PLE) tables")
    ap.add_argument("--no-vision", dest="vision", action="store_false", help="omit vision encoder weights")
    ap.add_argument("--no-mtp", dest="mtp", action="store_false", help="omit multi-token prediction (MTP) draft head")
    ap.add_argument("--threads", type=int, default=8, help="PyTorch CPU worker threads for quantization")
    a = ap.parse_args()
    if a.experts_gguf and (a.experts_kq or a.profile == "iq5"):
        ap.error("--experts-gguf takes the experts from a GGUF: it cannot be combined with --experts-kq or --profile iq5")
    if a.profile == "iq5":   # the published qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64 recipe
        if not a.imatrix:
            ap.error("--profile iq5 requires --imatrix PATH (imatrix/imatrix-mix-v2.pt from the HF repo)")
        a.experts_kq = a.experts_kq or ("gate=IQ5_KSw+Q4_K@mtp,up=IQ5_KSw+Q4_K@mtp,"
                                        "down=IQ5_Kw@0-19+IQ5_KSw@20-39+Q4_K@mtp")
        a.head_enc = a.head_enc or "q6g32"
        a.hc_up = a.hc_up or "f16@0-9"
    elif a.profile == "q5-stream":
        a.experts = "q5g64"
    elif a.profile == "q5k-max":
        if not a.experts_gguf:
            ap.error("--profile q5k-max requires --experts-gguf PATH (a Q5_K GGUF first shard)")
    a.hc_up = a.hc_up or "dense"
    a.dense = a.dense or "i8g64"
    if a.hc_up != "dense" and not re.fullmatch(r"f16(@\d+-\d+)?", a.hc_up):
        ap.error(f"--hc-up {a.hc_up}: expected dense, f16 or f16@A-B")
    torch.set_num_threads(a.threads)
    a.dense_t = a.dense + "_t"
    a.head_enc = a.head_enc or a.dense
    a.expert_gate = a.expert_gate or a.experts
    a.expert_up = a.expert_up or a.experts
    a.expert_down = a.expert_down or a.experts
    if a.experts_kq:
        a.experts_kq = dict(kv.split("=") for kv in a.experts_kq.split(","))
    t0 = time.time()
    ck = Ckpt(a.model)
    a.n_layers = json.load(open(f"{a.model}/config.json"))["text_config"]["num_hidden_layers"]
    if a.experts_kq:
        err = kq_check(a)
        if err:
            ap.error(err)
    a.gguf_t = {}
    if a.experts_gguf:
        sys.path.insert(0, os.path.join(WS, "llama.cpp/gguf-py"))
        from gguf import GGUFReader
        paths = [a.experts_gguf]
        if "-00001-of-" in a.experts_gguf:
            nsh = int(a.experts_gguf.split("-of-")[1][:5])
            paths = [a.experts_gguf.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, nsh + 1)]
        for pth in paths:
            for t in GGUFReader(pth).tensors:
                if "_exps" in t.name:
                    a.gguf_t[t.name] = t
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
                           "expert_down": a.expert_down, "dense": a.dense, "head_enc": a.head_enc,
                           "experts_gguf": os.path.abspath(a.experts_gguf) if a.experts_gguf else None,
                           "experts_kq": a.experts_kq, "hc_up": a.hc_up, "hc_down": a.hc_down, "gptq_dir": os.path.abspath(a.gptq_dir) if a.gptq_dir else None,
                           "imatrix": os.path.abspath(a.imatrix) if a.imatrix else None,
                           "ple": "q8_0" if a.ple else None, "rounding": "gptq" if a.gptq_dir else "rtn", "layers": a.layers},
             "tensors": [{k: v for k, v in e.items() if k not in ("src", "how", "lo", "hi", "layer", "part")} for e in es]}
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
            elif e["how"] == "kq":
                raw = kq_blocks(a, ck, e)
                iq = e["enc"].startswith("iq")
                p = SP.iq_repack(raw, e["enc"], e["shape"][-1]) if iq else SP.kq_repack(raw, e["enc"])
                for pn, (po, pnb) in e["parts"].items():
                    assert p[pn].nbytes == pnb, (e["name"], pn, p[pn].nbytes, pnb)
                    f.seek(data_start + po); f.write(p[pn].tobytes())
                w = load(ck, dict(e, how="rows1"))
                ref = (SP.dec_iq if iq else SP.dec_kq)({pn: v for pn, v in p.items()}, e["enc"], e["shape"][-1])
                e["rel_err"] = round(float(((torch.from_numpy(ref) - w.float().reshape(-1, w.shape[-1])) ** 2).sum()
                                           / (w.float() ** 2).sum().clamp_min(1e-30)) ** 0.5, 6)
            elif e["how"] == "gguf":
                gt = a.gguf_t[e["src"][0]]
                raw = np.asarray(gt.data).reshape(-1, gt.data.shape[-1])
                p = SP.kq_repack(raw, e["enc"])
                for pn, (po, pnb) in e["parts"].items():
                    assert p[pn].nbytes == pnb, (e["name"], pn, p[pn].nbytes, pnb)
                    f.seek(data_start + po); f.write(p[pn].tobytes())
                if i % 8 == 0:   # spot check: the repack decodes to the GGUF's values exactly
                    from gguf.quants import dequantize
                    ref = dequantize(np.asarray(gt.data[:1]), gt.tensor_type).reshape(-1, e["shape"][-1])
                    sub = {pn: v[:ref.shape[0]] for pn, v in p.items()}
                    assert np.array_equal(SP.dec_kq(sub, e["enc"], e["shape"][-1]), ref), e["name"]
                e["rel_err"] = None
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
            if dt > 1 or e["enc"] in ("q4g32", "q5g64", "q6g32", "q8_0", "q4k", "q5k", "q6k", "iq5k", "iq5ks") or i % 50 == 0:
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
