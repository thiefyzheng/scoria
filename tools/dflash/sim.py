"""DFlash2 acceptance on scoria's own greedy outputs (offline, CPU).

For every anchor position a in the generated part of each sequence, the drafter sees the target taps of positions
[0, a) (layers 19/23/27/31/35, the hyper-connection attention readout, dumped by scoria-run SCORIA_TAPS) and the
block [seq[a], MASK x 7] at positions a..a+7, and proposes 7 tokens. k(a) = how many match the target's greedy
continuation. Rounds are then simulated for draft budgets 1..7: AL = tokens per verify round.
Structure follows the MLX DFlash2 drafter (mlx_vlm speculative/drafters/dflash2) and SGLang's DFlash.
"""
import json, os, re, sys, math, time
import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(12)
D = os.path.dirname(os.path.abspath(__file__))
DR = os.path.expanduser("~/qwen4/Qwen4-35B-A3B-Dflash2")
TG = os.path.expanduser("~/qwen4/Qwen4-35B-A3B")
cfg = json.load(open(f"{DR}/config.json"))
dc = cfg["dflash_config"]
H, NH, NKV, HD = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
EPS, THETA, WIN = cfg["rms_norm_eps"], cfg["rope_theta"], cfg["sliding_window"]
BS, MASK, K, GS, TOPK = dc["block_size"], dc["mask_token_id"], dc["conv_kernel_size"], dc["conv_group_size"], dc["selector_top_k"]
NL = cfg["num_hidden_layers"]
f32 = torch.float32

W = {}
with safe_open(f"{DR}/model.safetensors", "pt") as f:
    for k in f.keys():
        W[k] = f.get_tensor(k).to(f32)
tgt_idx = json.load(open(f"{TG}/model.safetensors.index.json"))["weight_map"]
def tgt(name):
    with safe_open(f"{TG}/{tgt_idx[name]}", "pt") as f:
        return f.get_tensor(name)
EMB = tgt("model.language_model.embed_tokens.weight")          # bf16 [V, H]
LMH = tgt("lm_head.weight").to(f32)                             # [V, H]

def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
def rope(x, pos):   # x [..., T, HD], neox (split half)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    c, s = torch.cos(ang).to(f32), torch.sin(ang).to(f32)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

def conv(x, dyn, base):   # x [L, H]; dyn [L, K, groups]; base [K, H]; causal along the block
    L = x.shape[0]
    g = H // GS
    xb = x.view(L, g, GS)
    out = torch.zeros_like(xb)
    for o in range(K):
        v = xb if o == 0 else torch.cat([torch.zeros_like(xb[:o]), xb[:-o]], 0)
        out = out + (base[o].view(1, g, GS) + dyn[:, o].view(L, g, 1)) * v
    return out.view(L, H)

def conv_prepare(p, x):
    dyn = (x @ W[f"{p}.kernel_projection.weight"].T).view(x.shape[0], 2, K, H // GS)
    return conv(x, dyn[:, 0], W[f"{p}.base_kernel"][0]), dyn[:, 1]

def conv_finish(p, x, dyn):
    return conv(x, dyn, W[f"{p}.base_kernel"][1])

class Ctx:
    """Per-sequence context: h_ctx and each layer's K (normed, roped) / V for every tap position."""
    def __init__(self, taps):
        hc = rms(taps @ W["fc.weight"].T, W["hidden_norm.weight"])   # [N, H]
        pos = torch.arange(hc.shape[0])
        self.k, self.v = [], []
        for l in range(NL):
            p = f"layers.{l}.self_attn"
            k = (hc @ W[f"{p}.k_proj.weight"].T).view(-1, NKV, HD)
            k = rope(rms(k, W[f"{p}.k_norm.weight"]).transpose(0, 1), pos)   # [NKV, N, HD]
            v = (hc @ W[f"{p}.v_proj.weight"].T).view(-1, NKV, HD).transpose(0, 1)
            self.k.append(k); self.v.append(v)

def attn(l, x, ctx, a):
    p = f"layers.{l}.self_attn"
    L = x.shape[0]
    lo = max(0, a - (WIN - 1))                       # sliding window: the last WIN-1 context positions
    pos = torch.arange(a, a + L)
    q = rope(rms((x @ W[f"{p}.q_proj.weight"].T).view(L, NH, HD), W[f"{p}.q_norm.weight"]).transpose(0, 1), pos)
    kb = rope(rms((x @ W[f"{p}.k_proj.weight"].T).view(L, NKV, HD), W[f"{p}.k_norm.weight"]).transpose(0, 1), pos)
    vb = (x @ W[f"{p}.v_proj.weight"].T).view(L, NKV, HD).transpose(0, 1)
    k = torch.cat([ctx.k[l][:, lo:a], kb], 1)
    v = torch.cat([ctx.v[l][:, lo:a], vb], 1)
    S = a - lo
    rep = NH // NKV
    k = k.repeat_interleave(rep, 0); v = v.repeat_interleave(rep, 0)
    sc = (q @ k.transpose(1, 2)) / math.sqrt(HD)    # [NH, L, S+L]
    if cfg.get("is_causal", True):
        m = torch.ones(L, S + L, dtype=torch.bool)
        m[:, S:] = torch.tril(torch.ones(L, L, dtype=torch.bool))
        sc = sc.masked_fill(~m, float("-inf"))
    o = torch.softmax(sc, -1) @ v                    # [NH, L, HD]
    return o.transpose(0, 1).reshape(L, NH * HD) @ W[f"{p}.o_proj.weight"].T

def mlp(l, x):
    p = f"layers.{l}.mlp"
    return (torch.nn.functional.silu(x @ W[f"{p}.gate_proj.weight"].T) * (x @ W[f"{p}.up_proj.weight"].T)) @ W[f"{p}.down_proj.weight"].T

PC, SC_, HP = W["candidate_selector.predecessor_codebook"], W["candidate_selector.successor_codebook"], W["candidate_selector.hidden_projection.weight"]

@torch.no_grad()
def draft(ctx, anchor_tok, a):
    toks = torch.tensor([anchor_tok] + [MASK] * (BS - 1))
    x = EMB[toks].to(f32)
    for l in range(NL):
        p = f"layers.{l}"
        r = x
        xc, kern = conv_prepare(f"{p}.attention_conv", rms(x, W[f"{p}.input_layernorm.weight"]))
        x = r + conv_finish(f"{p}.attention_conv", attn(l, xc, ctx, a), kern)
        r = x
        xc, kern = conv_prepare(f"{p}.mlp_conv", rms(x, W[f"{p}.post_attention_layernorm.weight"]))
        x = r + conv_finish(f"{p}.mlp_conv", mlp(l, xc), kern)
    h = rms(x, W["norm.weight"])[1:]                 # the 7 proposal positions
    logits = (h @ LMH.T) * dc.get("output_multiplier", 1.0)
    un, cand = logits.topk(TOPK, -1)
    hp = h @ HP.T
    pred = anchor_tok
    path, plain = [], logits.argmax(-1).tolist()
    for j in range(BS - 1):
        edges = (PC[pred][None] * hp[j][None] * SC_[cand[j]]).sum(-1)
        pred = int(cand[j][int((un[j] + edges).argmax())])
        path.append(pred)
    return path, plain

def main():
    names = json.load(open(f"{D}/prompts_ids.json"))
    res = []
    t0 = time.time()
    only = os.environ.get("SIM_IDX")
    for i, pr in enumerate(names):
        if only is not None and i not in [int(x) for x in only.split(",")]:
            continue
        b = f"{D}/{os.environ.get("SIM_TAPS", "taps")}/{i:02d}"
        if not os.path.exists(b + ".out"):
            continue
        gen = list(map(int, re.search(r"generated:([\d ]+)", open(b + ".out").read()).group(1).split()))
        ids = pr["ids"]
        seq = ids + gen
        n = len(ids) + len(gen)                          # taps rows: one per fed token
        taps = torch.from_numpy(np.fromfile(b + ".taps", dtype=np.float32)).view(-1, 5 * H)
        assert taps.shape[0] == n, (taps.shape, n)
        if os.environ.get("SIM_CTX") == "zero": taps = torch.zeros_like(taps)
        ctx = Ctx(taps)
        P = len(ids)
        ks, kplain = [], []
        for a in range(P, n - (BS - 1)):                 # anchor = seq[a], the bonus token; context = taps [0, a)
            path, plain = draft(ctx, seq[a], a)
            truth = seq[a + 1 : a + BS]
            k = 0
            while k < BS - 1 and path[k] == truth[k]: k += 1
            kp = 0
            while kp < BS - 1 and plain[kp] == truth[kp]: kp += 1
            ks.append(k); kplain.append(kp)
        res.append({"name": pr["name"], "k": ks, "kplain": kplain})
        print(f"{pr['name']:14s} anchors {len(ks):5d}  mean k {np.mean(ks):.2f} (no selector {np.mean(kplain):.2f})  {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(os.environ.get("SIM_OUT", f"{D}/sim_res.json"), "w"))

if __name__ == "__main__":
    main()
