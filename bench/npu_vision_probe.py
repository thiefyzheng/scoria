"""Probe the Intel NPU with Qwen4's first vision QKV matrix and synthetic activations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import openvino as ov
from openvino import opset13 as ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    core = ov.Core()
    print("devices", core.available_devices, flush=True)
    name = "model.visual.blocks.0.attn.qkv.weight"
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    with (args.checkpoint / index["weight_map"][name]).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(size))[name]
        assert meta["dtype"] == "BF16"
        start, end = meta["data_offsets"]
        f.seek(8 + size + start)
        bits = np.frombuffer(f.read(end - start), "<u2").astype("<u4") << 16
        weight = bits.view("<f4").reshape(meta["shape"]).astype(np.float16)
    x = np.random.default_rng(42).standard_normal((256, weight.shape[1])).astype(np.float16)
    a = ops.parameter(x.shape, dtype=np.float16)
    model = ov.Model([ops.matmul(a, ops.constant(weight), False, True)], [a])
    compiled = core.compile_model(model, "NPU")
    times = []
    for _ in range(11):
        t = time.perf_counter()
        y = compiled([x])[0].astype(np.float32)
        times.append((time.perf_counter() - t) * 1000)
    ref = x.astype(np.float32) @ weight.astype(np.float32).T
    cos = np.vdot(y, ref) / (np.linalg.norm(y) * np.linalg.norm(ref))
    print(compiled.get_property("EXECUTION_DEVICES"), x.shape, weight.shape,
          "median ms", np.median(times[1:]), "cos", cos)


if __name__ == "__main__":
    main()
