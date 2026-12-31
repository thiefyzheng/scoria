"""Warm encoder latency and flattened embedding cosine. No image cache or text worker."""
import argparse
import ctypes as C
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def encoder(args, device):
    build = args.build
    if args.model == "qwen":
        from vision_5060m import VisionEncoderCPU, VisionEncoder5060M
        from igpu_vision import qwen_encoder
        model = str(args.target)
        if device == "cpu":
            enc = VisionEncoderCPU(model)
        elif device == "npu":
            from npu_vision import NPUVision
            enc = NPUVision("qwen", model)
        elif device == "igpu":
            enc = qwen_encoder(model, None, build / "libscoria_igpu_vision.so")
        else:
            enc = VisionEncoder5060M(model, str(build / "libscoria_vision.so"), mode="bf16")
        return lambda img: enc.encode_images([img])[0], enc.close

    from gguf_tokenizer import GgufTokenizer
    from nano_vision import NanoVision
    from glimmer_vision import GlimmerVision
    cls = NanoVision if args.model == "nano" else GlimmerVision
    suffix = "" if args.model == "glimmer" and device == "cpu" else "_" + device
    lib = build / f"libscoria_{args.model}_vision{suffix}.so"
    if device == "npu":
        lib = build / "libscoria_npu_preproc.so"
    enc = cls(lib, args.target, args.projector, device, GgufTokenizer(str(args.target)))
    if device == "npu":
        return lambda img: enc.npu.encode(np.ascontiguousarray(img)), enc.close
    native = getattr(enc.lib, args.model + "_vision_encode")

    def run(img):
        rgb = np.ascontiguousarray(img)
        count = C.c_int()
        p = native(enc.ctx, *img.size, rgb.ctypes.data, C.byref(count))
        if not p:
            raise RuntimeError(getattr(enc.lib, args.model + "_vision_error")())
        return np.ctypeslib.as_array(p, shape=(count.value, enc.width)).copy()
    return run, enc.close


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["nano", "glimmer", "qwen"])
    p.add_argument("target", type=Path)
    p.add_argument("--projector", type=Path)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--devices", nargs="+", choices=["cpu", "igpu", "npu", "5060m"], default=["cpu", "igpu", "5060m"])
    args = p.parse_args()
    if args.model != "qwen" and not args.projector:
        p.error("--projector required for GGUF")
    if args.devices[0] != "cpu" or args.repeat < 1:
        p.error("start with cpu and specify at least one repetition")
    for key in ("SCORIA_NANO_VISION_MODE", "SCORIA_GLIMMER_VISION_MODE"):
        os.environ.setdefault(key, "bf16")
    refs = {}
    print("RTX precision", os.environ["SCORIA_NANO_VISION_MODE"] if args.model == "nano"
          else os.environ["SCORIA_GLIMMER_VISION_MODE"] if args.model == "glimmer" else "bf16", flush=True)
    for device in args.devices:
        run, close = encoder(args, device)
        try:
            for size in args.sizes:
                y, x = np.indices((size, size))
                img = Image.fromarray(np.stack([x, y, (x ^ y)], -1).astype(np.uint8))
                run(img)
                times = []
                for _ in range(args.repeat):
                    start = time.perf_counter()
                    out = run(img)
                    times.append((time.perf_counter() - start) * 1000)
                if not out.size or not np.isfinite(out).all():
                    raise RuntimeError(f"{device} produced empty or nonfinite embeddings")
                a = out.astype(np.float64).ravel()
                b = refs.setdefault(size, a)
                cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                print(args.model, device, size, out.shape, f"{statistics.median(times):.2f} ms",
                      f"cos={cosine:.7f}", "samples", [round(v, 2) for v in times], flush=True)
        finally:
            close()


if __name__ == "__main__":
    main()
