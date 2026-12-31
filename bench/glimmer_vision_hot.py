"""Compare XTX per-image and grouped uploads, with embedding caches disabled."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from glimmer_vision import GlimmerVision


class Tokens:
    def encode(self, *args, **kwargs):
        return [1, 2, 3]


def vram():
    paths = Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
    return {p.parents[1].name: int(p.read_text()) // 2**20 for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("projector")
    parser.add_argument("--lib", default="build/libscoria_glimmer_vision.so")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    images = [Image.fromarray(rng.integers(256, size=(h, w, 3), dtype=np.uint8))
              for h, w in [(384, 384), (256, 512), (512, 512), (384, 384)]]
    vision = GlimmerVision(args.lib, args.target, args.projector, "xtx", Tokens())
    vision.ram_cache_bytes = vision.disk_cache_bytes = 0

    def run(label, count):
        start = time.perf_counter()
        tokens, (name, hashes) = vision.prepare_urls([2] * count, range_urls[:count],
                                                      lambda url: images[int(url)], 8192)
        elapsed = time.perf_counter() - start
        path = Path(name)
        try:
            rows = path.read_bytes()
        finally:
            path.unlink()
        immediate = vram()
        time.sleep(1)
        print(label, round(elapsed, 3), "s, MiB after return", immediate, "after 1s", vram(), flush=True)
        return elapsed, (tokens, hashes, rows)

    range_urls = list(map(str, range(len(images))))
    try:
        batch = vision._batch
        if batch is None:
            raise RuntimeError("rebuild the vision adapter for batching")
        print("initial MiB", vram(), flush=True)
        run("single", 1)
        vision._batch = None
        baseline, expected = run("per image", len(images))
        vision._batch = batch
        elapsed, actual = run("grouped", len(images))
        if expected != actual:
            raise AssertionError("prompt, hashes or embeddings changed")
        print(f"byte-identical, {baseline / elapsed:.2f}x speedup")
    finally:
        vision.close()


if __name__ == "__main__":
    main()
