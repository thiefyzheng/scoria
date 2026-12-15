import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import dashboard


def rec(t, **kw):
    r = {"t": t, "prompt": 1000, "reused": 900, "prefilled": 100, "prefill_ms": 50.0,
         "n_gen": 100, "decode_ms": 500.0, "tok_s": 200.0}
    r.update(kw)
    return r


def test_single_token_requests_have_no_decode_speed():
    assert dashboard.decode_tps(rec(1, n_gen=1, decode_ms=0.0, tok_s=1e6)) is None
    assert dashboard.decode_tps(rec(1, n_gen=5, decode_ms=0.0, tok_s=1e6)) is None
    assert dashboard.decode_tps(rec(1)) == 200.0


def test_decode_aggregate_ignores_placeholders():
    recs = [rec(i) for i in range(10)] + [rec(20, n_gen=1, decode_ms=0.0, tok_s=1e6)]
    agg, hist, timeline, recent = dashboard.aggregate(recs)
    assert agg["tok_s"]["avg"] == 200.0 and agg["tok_s"]["best"] == 200.0
    assert recent[0]["tok_s"] is None and timeline[-1]["tok_s"] is None


def test_since_restart_window():
    recs = [rec(t) for t in (100, 200, 300, 400)]
    assert [r["t"] for r in dashboard.filter_records(recs, "restart", started=250)] == [300, 400]
    assert len(dashboard.filter_records(recs, "restart", started=None)) == 4
