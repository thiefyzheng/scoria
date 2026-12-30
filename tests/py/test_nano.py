"""Set SCORIA_NANO_GGUF to the first UD-Q4_K_XL shard for the GPU check."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import serve


def test_nano_reasoning(monkeypatch):
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "THINK_O", 34)

    class Tokenizer:
        def decode(self, ids):
            return "".join(map(chr, ids))

    stream = serve.Stream(False, tok=Tokenizer(), think_c=35, tool_o=-1, stops=[2])
    assert stream.feed([34, 65, 35, 66, 2]) == [("reasoning_content", "A"), ("content", "B")]
    assert stream.finish() == []


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_greedy():
    # rdna-boosts-latest 236bc7c, temperature zero, same split checkpoint.
    cmd = [str(ROOT / "build/scoria-run"), os.environ["SCORIA_NANO_GGUF"], "--ids", "1,1000,2000"]
    result = subprocess.run(cmd + ["--gen", "6"], check=True, capture_output=True, text=True)
    assert "generated: 1032 1049 1046 1390 18135 55960" in result.stdout
    scores = result.stdout.split("top5")[-1].splitlines()[0].split()
    assert [int(pair.split(":")[0]) for pair in scores] == [1032, 2000, 1266, 1549, 1042]
    assert subprocess.run(cmd + ["--gen", "2046"]).returncode == 2


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_expert_cache(tmp_path):
    """Compare logits across cache sizes and optional 5060M vault.

    GPU cached kernels use FP16 fdot2 activations while CPU AVX2 misses use
    FP32 (mae ~1e-3, max |diff| ~1e-2). Verify exact argmax, exact top-5 IDs
    for all 9 positions, max |logit_diff| < 2.5e-2, and mae < 3e-3.
    """
    from array import array
    import re

    vocab = 262144
    n_pos = 9
    cmd = [str(ROOT / "build/scoria-run"), os.environ["SCORIA_NANO_GGUF"],
           "--ids", "1,1000,2000,1032,1049,1046,1390,18135,55960", "--quiet"]

    def read_logits(path):
        arr = array("f")
        arr.frombytes(path.read_bytes())
        assert len(arr) == n_pos * vocab
        return arr

    def top5_ids(arr, pos):
        sl = arr[pos * vocab:(pos + 1) * vocab]
        return sorted(range(vocab), key=lambda i: sl[i], reverse=True)[:5]

    configs = [(0, 0, "0"), (32, 1, "0"), (4096, 0, "0"), (4096, 1, "0")]
    if os.getenv("SCORIA_NANO_5060M", "4") != "0":
        configs.append((4096, 1, os.getenv("SCORIA_NANO_5060M", "4")))

    baseline = None
    base_top5 = None
    for mib, overlap, use_5060 in configs:
        dump = tmp_path / f"{mib}-{overlap}-{use_5060}"
        env = dict(os.environ, SCORIA_NANO_CACHE_STATS="1", SCORIA_NANO_CACHE_MIB=str(mib),
                   SCORIA_NANO_OVERLAP=str(overlap), SCORIA_NANO_5060M=use_5060)
        run = subprocess.run(cmd + ["--dump", str(dump)], check=True, env=env, capture_output=True, text=True)
        stats = re.findall(r"hits=(\d+) misses=(\d+) bytes=(\d+) evictions=(\d+)", run.stderr)
        assert len(stats) == n_pos
        for hits, misses, size, evictions in stats:
            assert int(hits) + int(misses) == 280
            assert int(size) % 3342336 == 0
        if use_5060 == "0":
            if mib == 0:
                assert all(h == "0" and e == "0" and b == "0" for h, _, b, e in stats)
            elif mib == 32:
                assert any(int(e) > 0 for _, _, _, e in stats)
            else:
                assert any(int(h) > 0 for h, _, _, _ in stats)
        logits = read_logits(dump)
        if baseline is None:
            baseline = logits
            base_top5 = [top5_ids(baseline, p) for p in range(n_pos)]
        else:
            diffs = [abs(a - b) for a, b in zip(logits, baseline)]
            max_diff = max(diffs)
            mae = sum(diffs) / len(diffs)
            assert max_diff < 2.5e-2, f"max logit diff {max_diff} for mib={mib} overlap={overlap} 5060m={use_5060}"
            assert mae < 3e-3, f"mae {mae} for mib={mib} overlap={overlap} 5060m={use_5060}"
            for p in range(n_pos):
                assert top5_ids(logits, p) == base_top5[p]
