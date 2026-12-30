"""Check benchmark reporting without loading a model."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import glimmer_ab as ab


def test_draft_metrics():
    metrics = ab.parse_out("""loaded muse-glimmer + DFlash-2 in 11.6 s (upload 10.0 s); K/V fp16; VRAM used 16.44 GiB of 23.98 GiB
prefilled 512 tokens (+DFlash-2 inject) in 0.428 s = 1196.6 tok/s
generated: 7 11
2 tokens in 0.050 s = 40.0 tok/s (steps=1, AL=1.00, draft=7.62ms verify=40.73ms inject=0.03ms)
""")
    assert metrics["tokens"] == [7, 11]
    assert metrics["draft_ms"] == 7.62
    assert metrics["prefill_tps"] == 1196.6
    assert metrics["vram_gib"] == 16.44


def test_slot_metrics():
    metrics = ab.parse_out("4 agents x 64 tokens in 2.325 s = 110.1 tok/s aggregate (27.5 tok/s per agent)")
    assert metrics["agg_tps"] == 110.1
    assert not ab.parity(None, None)["checked"]


def test_all_pairs_checked(monkeypatch, capsys):
    calls = []

    def fake(binary, args):
        calls.append(binary)
        return {"rc": 0, "metrics": {"gen_toks": 1, "tokens": [int(len(calls) == 2)],
                                     "decode_tps": [10, 30, 50, 10][len(calls) - 1]}}

    monkeypatch.setattr(ab, "run_one", fake)
    monkeypatch.setattr(sys, "argv", "bench --baseline b --candidate c --pack m --ids-file f --gen 1 --ctx 16 --runs 2".split())
    with pytest.raises(SystemExit) as exc:
        ab.main()
    assert exc.value.code == 1
    assert calls == ["b", "c", "c", "b"]
    report = json.loads(capsys.readouterr().out)
    assert report["speedup_cand_over_base"]["decode_tps"] == 4
    assert [pair["exact"] for pair in report["parity"]] == [False, True]


def test_tree_worker_metrics():
    from io import StringIO
    from types import SimpleNamespace
    from glimmer_engines import scoria
    from glimmer_tree import prompts, summarize

    cases = list(prompts())
    assert len(set(name for name, _ in cases)) == 16
    assert cases == list(prompts())
    proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(
        "R 0 2 10.0\nT 7 11 12 13\nD length 4 25.0 2 4 1\n"
        "R 0 2 10.0\nT 9 10 11 12\nD length 4 55.0 3 6 0\n"))
    rows = [scoria(proc, [1, 2], 4) for _ in range(2)]
    assert summarize(rows) == {"rounds": 5, "tokens_per_round": 1.2, "decode_tps": 100.0}
