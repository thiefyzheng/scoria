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
