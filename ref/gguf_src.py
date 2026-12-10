"""Weights of a llama.cpp GGUF (e.g. Unsloth's UD quants) in transformers' qwen4_moe layout, for ref_kld.py.

Every tensor the GGUF holds quantized (Q*_K, Q8_0, IQ*) is dequantized with gguf-py and mapped back to the
transformers parameter: fused tensors are split (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject, expert gate|up),
and the GDN value heads, which llama.cpp's converter reorders from grouped to tiled order, are put back. A mapping
is accepted only if the dequantized tensor is close to the BF16 one (relative RMS < MAX_REL), so a wrong split or
order cannot pass silently. Tensors the GGUF keeps in F32 / F16 / BF16 return None (the BF16 value stands).
"""
import sys
import numpy as np
import torch

import os
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data
sys.path.insert(0, os.path.join(WS, "llama.cpp/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
import os

LOSSLESS = {QT.F32, QT.F16, QT.BF16}
MAX_REL = 0.35
NK, NVPK, HD = 16, 2, 128   # GDN: 16 key heads, 2 value heads per key head, head dim 128


def untile(t, dim, hd):
    """inverse of llama.cpp's _reorder_v_heads (grouped -> tiled) along dim, for heads of size hd"""
    t = t.movedim(dim, 0)
    n = t.shape[0]
    rest = t.shape[1:]
    t = t.reshape(NVPK, NK, hd, *rest).permute(1, 0, 2, *range(3, 3 + len(rest))).reshape(n, *rest)
    return t.movedim(0, dim).contiguous()


class GGUFSource:
    def __init__(self, path):
        paths = [path]
        if "-00001-of-" in path:
            n = int(path.split("-of-")[1][:5])
            paths = [path.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
        self.t = {}
        for p in paths:
            for t in GGUFReader(p).tensors:
                self.t[t.name] = t
        self.log = []

    def qtype(self, name):
        return self.t[name].tensor_type

    def deq(self, name):
        t = self.t[name]
        return torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32))

    def rows(self, name, idx):
        """dequantized rows idx of a 2-D tensor (the n-gram table / token embedding)"""
        t = self.t[name]
        return torch.from_numpy(np.ascontiguousarray(dequantize(t.data[np.asarray(idx)], t.tensor_type),
                                                     dtype=np.float32))

    def _pick(self, label, ref, cands):
        ref = ref.float()
        best = None
        for tag, c in cands:
            if c.shape != ref.shape:
                continue
            rel = ((c - ref).norm() / ref.norm()).item()
            if best is None or rel < best[0]:
                best = (rel, tag, c)
        if best is None or best[0] > MAX_REL:
            raise ValueError(f"{label}: no mapping within {MAX_REL} (best {best[:2] if best else None})")
        self.log.append((label, best[1], best[0]))
        return best[2]

    def layer_param(self, i, n, ref):
        """dequantized GGUF value of layer i's parameter n (transformers name), or None to keep BF16"""
        b = f"blk.{i}."
        g = None
        if n == "linear_attn.in_proj_qkv.weight" or n == "linear_attn.in_proj_z.weight":
            name = b + "attn_qkv_gate.weight"
            if self.qtype(name) in LOSSLESS:
                return None
            w = self.deq(name)
            if n.endswith("qkv.weight"):
                w = w[:8192]
                v = torch.cat([w[:4096], untile(w[4096:], 0, HD)])
                return self._pick(f"{i}.{n}", ref, [("as-is", w), ("v untiled", v)])
            w = w[8192:]
            return self._pick(f"{i}.{n}", ref, [("as-is", w), ("untiled", untile(w, 0, HD))])
        if n in ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"):
            name = b + "ssm_beta_alpha.weight"
            if self.qtype(name) in LOSSLESS:
                return None
            w = self.deq(name)
            w = w[:32] if n.endswith("_b.weight") else w[32:]
            return self._pick(f"{i}.{n}", ref, [("as-is", w), ("untiled", untile(w, 0, 1))])
        if n == "linear_attn.out_proj.weight":
            name = b + "ssm_out.weight"
            if self.qtype(name) in LOSSLESS:
                return None
            w = self.deq(name)
            return self._pick(f"{i}.{n}", ref, [("as-is", w), ("untiled", untile(w, 1, HD))])
        if n == "mlp.experts.gate_up_proj":
            gq, uq = self.qtype(b + "ffn_gate_exps.weight"), self.qtype(b + "ffn_up_exps.weight")
            if gq in LOSSLESS and uq in LOSSLESS:
                return None
            w = torch.cat([self.deq(b + "ffn_gate_exps.weight"), self.deq(b + "ffn_up_exps.weight")], dim=1)
            return self._pick(f"{i}.{n} ({gq.name}/{uq.name})", ref, [("as-is", w)])
        if n.endswith("_hyper_connection.input_mix_weight_down.weight") or n.endswith("_hyper_connection.block_inject_weight.weight"):
            side = "attn" if n.startswith("attn") else "ffn"
            name = b + f"hc_{side}_down_inject.weight"
            if self.qtype(name) in LOSSLESS:
                return None
            w = self.deq(name)
            w = w[:256] if "down" in n.split(".")[1] else w[256:260]
            return self._pick(f"{i}.{n}", ref, [("as-is", w)])
        simple = {
            "mlp.experts.down_proj": "ffn_down_exps.weight",
            "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
            "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
            "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "attn_hyper_connection.input_mix_weight_up.weight": "hc_attn_up.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight": "hc_ffn_up.weight",
            "ple.key_proj.weight": "ple_key.weight",
            "ple.value_proj.weight": "ple_value.weight",
        }
        if n in simple:
            g = b + simple[n]
            if g not in self.t or self.qtype(g) in LOSSLESS:
                return None
            return self._pick(f"{i}.{n} ({self.qtype(g).name})", ref, [("as-is", self.deq(g))])
        return None   # norms, router, gates, conv, A_log, dt_bias, indexer: F32 / BF16 in the GGUF

    def mixer_param(self, n, ref):
        m = {"input_mix_weight_down.weight": "output_hc_down.weight", "input_mix_weight_up.weight": "output_hc_up.weight"}
        if n not in m or self.qtype(m[n]) in LOSSLESS:
            return None
        return self._pick(f"mixer.{n}", ref, [("as-is", self.deq(m[n]))])

    def head(self, ref):
        if self.qtype("output.weight") in LOSSLESS:
            return None
        return self._pick(f"head ({self.qtype('output.weight').name})", ref, [("as-is", self.deq("output.weight"))])
