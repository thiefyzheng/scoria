#!/usr/bin/env python3
"""Parity and latency benchmark: CPU libscoria_glimmer_vision.so vs RTX 5060M CUDA library.

Do NOT run while the GPUs are busy with other workloads.
"""
import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load_encoder(lib_path, target, projector, gpu):
    lib = C.CDLL(str(lib_path))
    lib.glimmer_vision_error.restype = C.c_char_p
    lib.glimmer_vision_free.argtypes = [C.c_void_p]
    lib.glimmer_vision_free.restype = None
    lib.glimmer_vision_init.argtypes = [C.c_char_p, C.c_char_p, C.c_bool, C.POINTER(C.c_int)]
    lib.glimmer_vision_init.restype = C.c_void_p
    lib.glimmer_vision_encode.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int)]
    lib.glimmer_vision_encode.restype = C.POINTER(C.c_float)

    width = C.c_int()
    t0 = time.perf_counter()
    ctx = lib.glimmer_vision_init(os.fsencode(target), os.fsencode(projector), gpu, C.byref(width))
    init_s = time.perf_counter() - t0
    if not ctx:
        raise RuntimeError(f"init failed for {lib_path}: {lib.glimmer_vision_error().decode()}")
    return lib, ctx, width.value, init_s


def encode_once(lib, ctx, width, rgb):
    h, w, _ = rgb.shape
    n = C.c_int()
    t0 = time.perf_counter()
    ptr = lib.glimmer_vision_encode(ctx, w, h, rgb.ctypes.data, C.byref(n))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not ptr:
        raise RuntimeError(f"encode failed: {lib.glimmer_vision_error().decode()}")
    arr = np.ctypeslib.as_array(ptr, shape=(n.value, width)).copy()
    return arr, dt_ms


def make_test_image(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = (xx * 255 // max(w - 1, 1)).astype(np.uint8)
    rgb[..., 1] = (yy * 255 // max(h - 1, 1)).astype(np.uint8)
    rgb[..., 2] = (((xx // 32) ^ (yy // 32)) & 1).astype(np.uint8) * 200
    return np.ascontiguousarray(rgb)


def cosine(a, b):
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Benchmark Glimmer vision CPU vs RTX 5060M CUDA.")
    ap.add_argument("--target", required=True, help="Path to Muse Glimmer text GGUF (used by CPU mtmd adapter)")
    ap.add_argument("--mmproj", required=True, help="Path to mmproj-Muse-Glimmer*.gguf")
    ap.add_argument("--cpu-lib", default=str(repo / "build" / "libscoria_glimmer_vision.so"))
    ap.add_argument("--cuda-lib", default=str(repo / "build" / "libscoria_glimmer_vision_5060m.so"))
    ap.add_argument("--image", default=None, help="Optional image file; otherwise synthetic images are used")
    ap.add_argument("--modes", default="bf16,fp8,nvfp4", help="Comma-separated SCORIA_GLIMMER_VISION_MODE values")
    ap.add_argument("--sizes", default="224x224,896x896,1280x720", help="Synthetic WxH test sizes")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()

    if args.image:
        rgb = np.ascontiguousarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
        cases = [(f"{rgb.shape[1]}x{rgb.shape[0]}", rgb)]
    else:
        cases = []
        for s in args.sizes.split(","):
            w, h = map(int, s.strip().lower().split("x"))
            cases.append((f"{w}x{h}", make_test_image(w, h)))

    cpu_refs = {}
    if not args.skip_cpu:
        lib, ctx, width, init_s = load_encoder(args.cpu_lib, args.target, args.mmproj, False)
        print(f"[CPU] init={init_s:.2f}s width={width}")
        try:
            for name, rgb in cases:
                out, ms = encode_once(lib, ctx, width, rgb)
                cpu_refs[name] = out
                print(f"  [CPU]  {name:10s} shape={out.shape} time={ms:.1f}ms finite={bool(np.isfinite(out).all())}")
        finally:
            lib.glimmer_vision_free(ctx)

    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        os.environ["SCORIA_GLIMMER_VISION_MODE"] = mode
        lib, ctx, width, init_s = load_encoder(args.cuda_lib, args.target, args.mmproj, True)
        print(f"\n[CUDA:{mode}] init={init_s:.2f}s width={width}")
        try:
            for name, rgb in cases:
                # Warmup
                out, warm_ms = encode_once(lib, ctx, width, rgb)
                times = []
                for _ in range(max(1, args.repeats)):
                    out, ms = encode_once(lib, ctx, width, rgb)
                    times.append(ms)
                med_ms = float(np.median(times))
                extra = ""
                if name in cpu_refs:
                    ref = cpu_refs[name]
                    if ref.shape == out.shape:
                        diff = np.abs(out - ref)
                        extra = f" cos={cosine(out, ref):.6f} max_diff={diff.max():.4f} mae={diff.mean():.5f}"
                    else:
                        extra = f" SHAPE_MISMATCH(ref={ref.shape})"
                print(f"  [{mode:5s}] {name:10s} shape={out.shape} warm={warm_ms:.1f}ms med={med_ms:.1f}ms "
                      f"finite={bool(np.isfinite(out).all())}{extra}")
        finally:
            lib.glimmer_vision_free(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
