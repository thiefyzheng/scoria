"""RTX 5060M (Blackwell FP8 / NVFP4) Vision Encoder wrapper for Qwen4-35B-A3B.

Loads model.visual.* weights from the HF checkpoint's safetensors shards onto the 5060M
via libscoria_vision.so and produces exact [N_vis, 2048] embeddings + 3D mRoPE positions.
"""
import ctypes, json, math, os, time
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

PATCH = 16
MERGE = 2
TEMPORAL = 2
FACTOR = PATCH * MERGE  # 32


def smart_resize(h: int, w: int, min_pixels: int = 65536, max_pixels: int = 1048576):
    """Resize (h, w) to multiples of 32 within [min_pixels, max_pixels], preserving aspect ratio."""
    h_bar = max(FACTOR, round(h / FACTOR) * FACTOR)
    w_bar = max(FACTOR, round(w / FACTOR) * FACTOR)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / FACTOR) * FACTOR
        w_bar = math.ceil(w * beta / FACTOR) * FACTOR
    return h_bar, w_bar


def image_to_patches(pil_img, min_pixels: int = 65536, max_pixels: int = 1048576):
    """Convert a PIL image to Qwen4VL spatial-merge-ordered patches [N, 1536] float32 and (1, grid_h, grid_w)."""
    from PIL import Image
    img = pil_img.convert("RGB")
    w, h = img.size
    rh, rw = smart_resize(h, w, min_pixels=min_pixels, max_pixels=max_pixels)
    if (rw, rh) != (w, h):
        img = img.resize((rw, rh), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [H, W, 3], mean=0.5 std=0.5
    # Duplicate frame for temporal_patch_size = 2 -> [2, 3, H, W]
    chw = np.transpose(arr, (2, 0, 1))
    tchw = np.stack([chw, chw], axis=0)  # [2, 3, H, W]
    gh, gw = rh // PATCH, rw // PATCH
    # Match Qwen2VLImageProcessor patchify:
    # (grid_t=1, temporal=2, C=3, gh//2, merge=2, patch=16, gw//2, merge=2, patch=16)
    # -> (grid_t, gh//2, gw//2, merge_h, merge_w, C, temporal, patch_h, patch_w)
    x = tchw.reshape(1, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = np.ascontiguousarray(x.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH), dtype=np.float32)
    return patches, (1, gh, gw)


def compute_mrope_3d(input_ids, grid_thw, image_token_id: int = 248056, merge_size: int = 2):
    """Compute exact Qwen4 3D mRoPE positions [N, 3] int32 and scalar rope_delta for decode."""
    n = len(input_ids)
    pos3 = np.zeros((n, 3), dtype=np.int32)
    img_iter = iter(grid_thw)
    cur_pos = 0
    i = 0
    while i < n:
        if input_ids[i] != image_token_id:
            pos3[i, 0] = cur_pos
            pos3[i, 1] = cur_pos
            pos3[i, 2] = cur_pos
            cur_pos += 1
            i += 1
        else:
            t, h, w = next(img_iter)
            llm_h, llm_w = h // merge_size, w // merge_size
            cnt = t * llm_h * llm_w
            idx = 0
            for ti in range(t):
                for hi in range(llm_h):
                    for wi in range(llm_w):
                        pos3[i + idx, 0] = cur_pos + ti
                        pos3[i + idx, 1] = cur_pos + hi
                        pos3[i + idx, 2] = cur_pos + wi
                        idx += 1
            cur_pos += max(t, llm_h, llm_w)
            i += cnt
    rope_delta = cur_pos - n
    return pos3, int(rope_delta)


class VisionEncoder5060M:
    def __init__(self, model_dir: str, lib_path: str, mode: str = "nvfp4"):
        t0 = time.time()
        self.lib = ctypes.CDLL(lib_path)
        self.lib.scoria_vision_create.argtypes = [ctypes.c_int]
        self.lib.scoria_vision_create.restype = ctypes.c_void_p
        self.lib.scoria_vision_destroy.argtypes = [ctypes.c_void_p]
        self.lib.scoria_vision_trim_scratch.argtypes = [ctypes.c_void_p]
        self.lib.scoria_vision_load_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
        ]
        self.lib.scoria_vision_load_bf16.restype = ctypes.c_int
        self.lib.scoria_vision_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.scoria_vision_forward.restype = ctypes.c_int

        mode_id = {"bf16": 0, "fp8": 1, "nvfp4": 2}[mode.lower()]
        self.mode = mode.lower()
        self.ctx = self.lib.scoria_vision_create(mode_id)
        if not self.ctx:
            raise RuntimeError("scoria_vision_create failed")

        # Load visual.* weights from safetensors shards
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        wm = idx["weight_map"]
        by_shard = {}
        for k, sf in wm.items():
            if k.startswith("model.visual."):
                by_shard.setdefault(sf, []).append(k)

        self.pos_embed = None
        for sf, keys in sorted(by_shard.items()):
            with safe_open(os.path.join(model_dir, sf), framework="pt") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    if k == "model.visual.pos_embed.weight":
                        self.pos_embed = t.float().numpy()  # [2304, 1152]
                        continue
                    t_u16 = t.contiguous().view(torch.uint16).numpy()
                    if t.ndim == 1:
                        n0, n1 = t.shape[0], 1
                    else:
                        n0 = t.shape[0]
                        n1 = int(t.numel() // n0)
                    rc = self.lib.scoria_vision_load_bf16(
                        self.ctx, k.encode("utf-8"), t_u16.ctypes.data, n0, n1
                    )
                    if rc != 0:
                        raise RuntimeError(f"scoria_vision_load_bf16 failed for {k}")

        # Precompute axial 2D RoPE inv_freq (head_dim=72 -> spatial_dim=36 -> 18 freqs, theta=10000)
        cfg = json.load(open(os.path.join(model_dir, "config.json")))["vision_config"]
        theta = float(cfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
        self.inv_freq = (1.0 / (theta ** (np.arange(0, 36, 2, dtype=np.float32) / 36.0))).astype(np.float32)
        self.num_grid_per_side = int(round(math.sqrt(self.pos_embed.shape[0])))
        label = {"bf16": "BF16 (cuBLASLt)", "fp8": "FP8 E4M3 (cuBLASLt)", "nvfp4": "NVFP4 (mxf4nvf4)"}[self.mode]
        print(f"5060M vision encoder ({label}) loaded in {time.time() - t0:.2f}s", flush=True)

    def encode_patches(self, patches_list, grid_thw_list):
        """Run 5060M ViT on pre-patchified images. Returns float32 [N_total/4, 2048]."""
        pixels = np.ascontiguousarray(np.concatenate(patches_list, axis=0), dtype=np.float32)
        N = pixels.shape[0]
        grid_t = torch.tensor(grid_thw_list, dtype=torch.long)

        # Bilinear pos_embed interpolation (exact match to Qwen4MoeVisionModel)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_t, num_grid_per_side=self.num_grid_per_side, mode="bilinear",
            align_corners=True, spatial_merge_size=MERGE
        )
        idx_np = indices.numpy()
        w_np = weights.numpy()[:, :, None]  # [N, 4, 1]
        pos_emb = np.ascontiguousarray((self.pos_embed[idx_np] * w_np).sum(axis=1), dtype=np.float32)

        # Axial 2D RoPE cos/sin [N, 72]
        pos_ids = get_vision_position_ids(grid_t, MERGE).numpy().astype(np.float32)  # [N, 2]
        freqs = pos_ids[:, :, None] * self.inv_freq[None, None, :]  # [N, 2, 18]
        freqs = freqs.reshape(N, 36)
        freqs_full = np.concatenate([freqs, freqs], axis=-1)  # [N, 72]
        cos_a = np.ascontiguousarray(np.cos(freqs_full), dtype=np.float32)
        sin_a = np.ascontiguousarray(np.sin(freqs_full), dtype=np.float32)

        cu = [0]
        for t, h, w in grid_thw_list:
            cu.append(cu[-1] + t * h * w)
        cu_np = np.asarray(cu, dtype=np.int32)
        out = np.empty((N // 4, 2048), dtype=np.float32)

        rc = self.lib.scoria_vision_forward(
            self.ctx, N, len(grid_thw_list),
            pixels.ctypes.data, pos_emb.ctypes.data,
            cos_a.ctypes.data, sin_a.ctypes.data,
            cu_np.ctypes.data, out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError("scoria_vision_forward failed")
        return out

    def encode_images(self, pil_images, min_pixels: int = 65536, max_pixels: int = 1048576):
        patches_list, grids = [], []
        for img in pil_images:
            p, g = image_to_patches(img, min_pixels=min_pixels, max_pixels=max_pixels)
            patches_list.append(p)
            grids.append(g)
        embeds = self.encode_patches(patches_list, grids)
        return embeds, grids

    def trim_scratch(self):
        if getattr(self, "ctx", None):
            self.lib.scoria_vision_trim_scratch(self.ctx)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.scoria_vision_destroy(self.ctx)
            self.ctx = None


def read_pack_visual(pack_path):
    """`model.visual.*` (bf16 / f32, stored raw on the host side of the pack) and the checkpoint config from a .scoria
    pack, or (None, None) if the pack has no vision tower (converted with --no-vision)."""
    import struct
    with open(pack_path, "rb") as f:
        if f.read(8) != b"SCORIA\0\1":
            return None, None
        hlen, data0 = struct.unpack("<QQ", f.read(16))
        h = json.loads(f.read(hlen).rstrip(b"\0"))
        tensors = h["tensors"] if isinstance(h["tensors"], list) else list(h["tensors"].values())
        vis = [t for t in tensors if t["name"].startswith("model.visual.")]
        if not vis:
            return None, None
        dt = {"bf16": torch.bfloat16, "f32": torch.float32}
        sd = {}
        for t in vis:
            if t["enc"] not in dt:
                raise ValueError(f"{t['name']}: vision tensor encoded as {t['enc']} (expected bf16/f32)")
            off, n = t["parts"]["data"]
            f.seek(data0 + off)
            buf = bytearray(f.read(n))
            x = torch.frombuffer(buf, dtype=dt[t["enc"]]).reshape(t["shape"])
            sd[t["name"][len("model.visual."):]] = x.to(torch.bfloat16)
        return sd, h.get("config")


class VisionEncoderCPU:
    """Pure-CPU PyTorch/transformers fallback for Qwen4-35B-A3B vision (zero XTX VRAM, no CUDA required).

    Lazy-loads only `model.visual.*` on first image encode: from the HF checkpoint's safetensors shards when the model
    directory has them, else from the .scoria pack (packs carry the vision tower unless converted with --no-vision; a
    setup-wizard install has only the pack).
    """

    def __init__(self, model_dir: str, pack: str = None):
        self.model_dir = model_dir
        self.pack = pack
        self.model = None

    def _checkpoint_has_visual(self):
        p = os.path.join(self.model_dir, "model.safetensors.index.json")
        if not os.path.exists(p):
            return False
        shards = {v for k, v in json.load(open(p))["weight_map"].items() if k.startswith("model.visual.")}
        return bool(shards) and all(os.path.exists(os.path.join(self.model_dir, s)) for s in shards)

    def _ensure_loaded(self):
        if self.model is not None:
            return
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
        t0 = time.time()
        cfg = json.load(open(os.path.join(self.model_dir, "config.json")))["vision_config"]
        if self._checkpoint_has_visual():
            src = "checkpoint"
            idx = json.load(open(os.path.join(self.model_dir, "model.safetensors.index.json")))["weight_map"]
            by_shard = {}
            for k, shard in idx.items():
                if k.startswith("model.visual."):
                    by_shard.setdefault(shard, []).append(k)
            sd = {}
            for shard, keys in by_shard.items():
                with safe_open(os.path.join(self.model_dir, shard), framework="pt", device="cpu") as f:
                    for k in keys:
                        sd[k[len("model.visual."):]] = f.get_tensor(k).to(torch.bfloat16)
        else:
            src = "pack"
            sd, pcfg = read_pack_visual(self.pack) if self.pack else (None, None)
            if sd is None:
                raise RuntimeError("no vision weights: the model directory has no checkpoint shards with model.visual.* "
                                   "and the pack has no vision tower (converted with --no-vision?); run with --no-vision")
            if pcfg and "vision_config" in pcfg:
                cfg = pcfg["vision_config"]
        vcfg = Qwen4MoeVisionConfig(**cfg)
        vcfg._attn_implementation = "sdpa"
        model = Qwen4MoeVisionModel(vcfg).to(dtype=torch.bfloat16)
        model.load_state_dict(sd, strict=True)
        model.eval()
        self.model = model
        print(f"CPU vision encoder (BF16, from the {src}) loaded in {time.time() - t0:.2f}s", flush=True)

    def encode_images(self, pil_images, min_pixels: int = 65536, max_pixels: int = 1048576):
        self._ensure_loaded()
        patches_list, grids = [], []
        for img in pil_images:
            p, g = image_to_patches(img, min_pixels=min_pixels, max_pixels=max_pixels)
            patches_list.append(p)
            grids.append(g)
        pixels = torch.from_numpy(np.concatenate(patches_list, axis=0)).to(torch.bfloat16)
        grid_t = torch.tensor(grids, dtype=torch.long)
        with torch.inference_mode():
            out = self.model(pixels, grid_thw=grid_t)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out[0]
        return np.ascontiguousarray(emb.float().cpu().numpy(), dtype=np.float32), grids

    def trim_scratch(self):
        pass

    def close(self):
        self.model = None
