"""Zero-GPU tests for tools/dashboard.py: request-log tailing, aggregation, prefix-cache hit rate, cache budget
utilisation, SSD block-cache directory scan and the /api/stats HTTP feed (backend offline, GPU probing off).

Run: python3 -m pytest -v tests/py/test_dashboard.py
"""
import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import dashboard as D  # noqa: E402  (import must not parse sys.argv, touch the GPU or the network)


def rec(t, prompt=1000, reused=0, prefill_ms=100.0, n_gen=50, tok_s=80.0, **kw):
    r = {"t": t, "prompt": prompt, "reused": reused, "prefilled": prompt - reused, "prefill_ms": prefill_ms,
         "n_gen": n_gen, "tok_s": tok_s, "steps": 25, "drafted": 40, "accepted": 30, "reason": "stop",
         "effort": "high", "tool_calls": 0, "phases": {"think": 10, "content": 40, "tool": 0}}
    r.update(kw)
    return r


# --------------------------------------------------------------------------- import / config
def test_import_uses_defaults_without_argv():
    assert D.A.port == 8095 and D.A.no_gpu is False
    assert D.BE == "http://127.0.0.1:8090"


def test_configure_rebinds_globals(tmp_path, monkeypatch):
    for k in ("A", "BE", "LOG"):
        monkeypatch.setattr(D, k, getattr(D, k))       # restored after the test
    log = tmp_path / "x.jsonl"
    D.configure(["--backend", "http://h:1/", "--log", str(log), "--cache-dir", str(tmp_path), "--no-gpu"])
    assert D.BE == "http://h:1" and D.A.cache_dir == str(tmp_path) and D.A.no_gpu
    assert D.LOG.path == str(log)


# --------------------------------------------------------------------------- LogStore
def test_logstore_missing_then_empty_file(tmp_path):
    p = tmp_path / "log.jsonl"
    s = D.LogStore(str(p))
    s.refresh()
    assert s.snapshot() == [] and s.loaded is False
    p.write_text("")
    s.refresh()                                         # empty file: size == off == 0 must not crash
    s.refresh()
    assert s.snapshot() == [] and s.loaded is True


def test_logstore_incremental_partial_lines_and_junk(tmp_path):
    p = tmp_path / "log.jsonl"
    full = json.dumps(rec(1, text="drop me")) + "\n"
    p.write_text(full + "not json\n[1,2]\n" + json.dumps(rec(2))[:10])   # trailing partial line
    s = D.LogStore(str(p))
    s.refresh()
    got = s.snapshot()
    assert len(got) == 1 and "text" not in got[0]
    assert got[0]["think"] == 10 and got[0]["content"] == 40 and got[0]["tool"] == 0
    with open(p, "a") as f:
        f.write(json.dumps(rec(2))[10:] + "\n")
    s.refresh()
    assert [r["t"] for r in s.snapshot()] == [1, 2]


def test_logstore_truncation_reloads_and_cap(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text("".join(json.dumps(rec(i)) + "\n" for i in range(10)))
    s = D.LogStore(str(p), cap=4)
    s.refresh()
    assert [r["t"] for r in s.snapshot()] == [6, 7, 8, 9]
    p.write_text(json.dumps(rec(99)) + "\n")            # rotated: smaller than the old offset
    s.refresh()
    assert [r["t"] for r in s.snapshot()] == [99]


# --------------------------------------------------------------------------- prefix hit rate
def test_prefix_metrics_empty():
    m = D.prefix_metrics([])
    assert m["requests"] == 0 and m["hit_rate"] is None and m["token_reuse"] is None
    assert m["recent_hit_rate"] is None and m["saved_prefill_s"] is None


def test_prefix_metrics_hits_and_token_reuse():
    recs = [rec(1, reused=0), rec(2, reused=600), rec(3, reused=900), rec(4, reused=0)]
    m = D.prefix_metrics(recs)
    assert (m["hits"], m["misses"], m["hit_rate"]) == (2, 2, 0.5)
    assert m["reused_tokens"] == 1500 and m["prompt_tokens"] == 4000
    assert m["token_reuse"] == pytest.approx(0.375)
    # prefilled = 1000+400+100+1000 = 2500 tok in 0.4 s -> 6250 tok/s; 1500 reused tok ~ 0.24 s avoided
    assert m["saved_prefill_s"] == pytest.approx(0.2, abs=0.05)


def test_prefix_metrics_recent_window_uses_latest_by_time():
    recs = [rec(t, reused=(500 if t >= 8 else 0)) for t in range(10)]
    recs.reverse()                                       # log order must not matter
    m = D.prefix_metrics(recs, window=4)
    assert m["recent_n"] == 4 and m["recent_hit_rate"] == 0.5
    assert m["recent_token_reuse"] == pytest.approx(0.25)
    assert m["hit_rate"] == 0.2


def test_prefix_metrics_tolerates_missing_fields():
    m = D.prefix_metrics([{"t": 1}, {"reused": None, "prompt": None}, {"reused": 5, "prompt": 10}])
    assert m["hits"] == 1 and m["hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["token_reuse"] == 0.5 and m["saved_prefill_s"] is None


# --------------------------------------------------------------------------- /cache utilisation
def test_cache_utilization_derives_fields_without_mutating():
    raw = {"loaded": True, "entries": 4, "used_mb": 3072.0, "budget_mb": 4096.0, "ttl_s": 1800,
           "hits": 8, "reused_tokens": 40000}
    c = D.cache_utilization(raw)
    assert "util_pct" not in raw
    assert c["util_pct"] == 75.0 and c["free_mb"] == 1024.0
    assert c["avg_entry_mb"] == 768.0 and c["avg_reused_per_hit"] == 5000.0
    assert c["ttl_s"] == 1800


@pytest.mark.parametrize("raw", [
    {"entries": 0, "used_mb": 0.0, "budget_mb": 0.0, "hits": 0, "reused_tokens": 0},   # cache disabled
    {"entries": 0},                                                                     # sparse reply
])
def test_cache_utilization_zero_budget_and_sparse(raw):
    c = D.cache_utilization(raw)
    assert c["util_pct"] is None and c["free_mb"] is None
    assert c["avg_entry_mb"] is None and c["avg_reused_per_hit"] is None


def test_cache_utilization_over_budget_clamps_free():
    c = D.cache_utilization({"entries": 1, "used_mb": 5000.0, "budget_mb": 4096.0})
    assert c["util_pct"] > 100 and c["free_mb"] == 0.0


def test_cache_stats_backend_offline(monkeypatch):
    monkeypatch.setattr(D, "BE", "http://127.0.0.1:1")
    c = D.cache_stats()
    assert c["available"] is False and c["error"]


def test_cache_stats_online(monkeypatch):
    monkeypatch.setattr(D, "_get_json", lambda url, timeout=3: {"entries": 2, "used_mb": 512.0,
                                                                "budget_mb": 2048.0, "hits": 3, "reused_tokens": 9})
    c = D.cache_stats()
    assert c["available"] is True and c["util_pct"] == 25.0 and c["avg_reused_per_hit"] == 3.0


# --------------------------------------------------------------------------- SSD block cache scan
def mk_ssd(root, snaps=(), blocks=()):
    (root / "blocks").mkdir(parents=True, exist_ok=True)
    for name, size in snaps:
        (root / name).write_bytes(b"\0" * size)
    for name, size in blocks:
        (root / "blocks" / name).write_bytes(b"\0" * size)


def test_scan_ssd_cache_unconfigured_and_missing(tmp_path):
    assert D.scan_ssd_cache("")["available"] is False
    r = D.scan_ssd_cache(str(tmp_path / "nope"))
    assert r["available"] is False and "not found" in r["error"]


def test_scan_ssd_cache_counts_snapshots_and_blocks(tmp_path):
    mib = 2**20
    mk_ssd(tmp_path,
           snaps=[("a.sckv", 2 * mib), ("b.sckv", mib), ("c.sckv.tmp", mib), ("notes.txt", mib)],
           blocks=[("%016x.blk" % 1, 3 * mib), ("%016x.blk" % 2, 3 * mib),
                   ("short.blk", mib), ("%016x.blk.tmp" % 3, mib)])
    r = D.scan_ssd_cache(str(tmp_path))
    assert r["available"] and r["dir"] == str(tmp_path)
    assert (r["snapshots"], r["snapshot_mb"]) == (2, 3.0)
    assert (r["blocks"], r["block_mb"], r["avg_block_mb"]) == (2, 6.0, 3.0)
    assert r["block_tokens"] == 2 * D.CACHE_BLK_TOK == 1024
    assert r["total_gb"] == pytest.approx(9 / 1024, abs=1e-3)
    assert r["newest_t"] is not None
    assert r["fs_total_gb"] > 0 and 0 <= r["fs_used_pct"] <= 100


def test_scan_ssd_cache_empty_dir_and_no_blocks_subdir(tmp_path):
    r = D.scan_ssd_cache(str(tmp_path))
    assert r["available"] and r["snapshots"] == r["blocks"] == 0
    assert r["avg_block_mb"] is None and r["newest_t"] is None and r["total_gb"] == 0


def test_scan_ssd_cache_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    mk_ssd(tmp_path / "kvcache", snaps=[("x.sckv", 10)])
    r = D.scan_ssd_cache("~/kvcache")
    assert r["available"] and r["snapshots"] == 1 and r["dir"] == str(tmp_path / "kvcache")


def test_ssd_stats_is_rate_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(D.A, "cache_dir", str(tmp_path))
    monkeypatch.setattr(D.A, "ssd_ttl", 3600)
    monkeypatch.setitem(D._ssd_cache, "data", None)
    monkeypatch.setitem(D._ssd_cache, "t", 0.0)
    assert D.ssd_stats()["snapshots"] == 0
    mk_ssd(tmp_path, snaps=[("n.sckv", 1)])
    assert D.ssd_stats()["snapshots"] == 0               # cached within ttl
    monkeypatch.setattr(D.A, "ssd_ttl", 0)
    assert D.ssd_stats()["snapshots"] == 1


# --------------------------------------------------------------------------- aggregate
def test_aggregate_empty():
    agg, hist, timeline, recent = D.aggregate([])
    assert agg["requests"] == 0 and agg["accept_rate"] is None and agg["cache_reuse"] is None
    assert agg["tok_s"]["avg"] is None and hist["counts"] == [] and timeline == [] and recent == []


def test_aggregate_basic_and_histogram():
    recs = [rec(i, reused=500 * (i % 2), tok_s=60.0 + i) for i in range(20)]
    agg, hist, timeline, recent = D.aggregate(recs)
    assert agg["requests"] == 20 and agg["accept_rate"] == 0.75
    assert agg["cache_reuse"] == pytest.approx(0.25)
    assert agg["tok_s"]["best"] == 79.0 and agg["tok_s"]["worst"] == 60.0
    assert sum(hist["counts"]) == 20 and len(hist["counts"]) == 12
    assert len(timeline) == 20 and timeline[1]["reuse"] == 0.5
    assert len(recent) == 20 and recent[0]["t"] == 19
    assert agg["phases"] == {"think": 0, "content": 0, "tool": 0}   # raw recs (not LogStore) carry no phase keys


def test_pct_bounds():
    assert D._pct([], 50) is None
    assert D._pct([3, 1, 2], 0) == 1 and D._pct([3, 1, 2], 100) == 3 and D._pct([3, 1, 2], 50) == 2


# --------------------------------------------------------------------------- HTTP feed
@pytest.fixture
def http(tmp_path, monkeypatch):
    log = tmp_path / "serve-log.jsonl"
    log.write_text("".join(json.dumps(rec(i, reused=(800 if i else 0))) + "\n" for i in range(3)))
    mk_ssd(tmp_path / "kv", snaps=[("s.sckv", 100)], blocks=[("%016x.blk" % 7, 200)])
    monkeypatch.setattr(D, "A", D.build_parser().parse_args(
        ["--log", str(log), "--cache-dir", str(tmp_path / "kv"), "--no-gpu", "--ssd-ttl", "0"]))
    monkeypatch.setattr(D, "BE", "http://127.0.0.1:1")      # nothing listens on port 1
    monkeypatch.setattr(D, "LOG", D.LogStore(str(log)))
    monkeypatch.setitem(D._srv_cache, "data", None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), D.H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_http_stats_offline_backend(http):
    with urllib.request.urlopen(http + "/api/stats", timeout=10) as r:
        assert r.headers["Content-Type"] == "application/json"
        d = json.load(r)
    assert d["server"]["online"] is False and d["cache"]["available"] is False
    assert d["gpu"]["available"] is False
    assert d["agg"]["requests"] == 3
    assert d["prefix"]["hits"] == 2 and d["prefix"]["hit_rate"] == pytest.approx(0.6667, abs=1e-4)
    assert d["ssd"]["available"] and d["ssd"]["snapshots"] == 1 and d["ssd"]["blocks"] == 1


def test_http_page_and_404(http):
    with urllib.request.urlopen(http + "/dashboard", timeout=10) as r:
        page = r.read().decode()
    assert "renderSsd" in page and "prefix hit rate" in page and 'id="c-ssd"' in page
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(http + "/nope", timeout=10)
    assert e.value.code == 404


def test_http_unload_proxies_backend_error(http):
    req = urllib.request.Request(http + "/api/unload", data=b"", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    body = json.load(e.value)
    assert e.value.code == 502 and "error" in body
    assert "<urlopen error" not in body["error"]


def test_http_chat_and_favicon(http):
    with urllib.request.urlopen(http + "/", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("text/html")
        root_chat = r.read().decode()
    assert 'href="/"' in root_chat and 'href="/dashboard"' in root_chat and "/v1/chat/completions" in root_chat
    with urllib.request.urlopen(http + "/chat", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("text/html")
        chat = r.read().decode()
    assert 'href="/"' in chat and 'href="/dashboard"' in chat and "/v1/chat/completions" in chat
    assert 'href="/favicon.svg"' in chat
    with urllib.request.urlopen(http + "/favicon.svg", timeout=10) as r:
        assert r.headers["Content-Type"] == "image/svg+xml"
        svg = r.read().decode()
    assert "<svg" in svg and "Scoria Logo" in svg


@pytest.mark.parametrize("method,path", [
    ("POST", "/v1/../unload"),
    ("POST", "/v1/%2e%2e/unload"),
    ("GET", "/v1/../health"),
    ("GET", "/v1/../api/stats"),
    ("POST", "/v1/../api/unload"),
])
def test_http_v1_path_traversal_rejected(http, method, path):
    req = urllib.request.Request(http + path, data=(b"{}" if method == "POST" else None), method=method)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 404


def test_http_v1_proxy_offline_gives_502(http):
    req = urllib.request.Request(http + "/v1/models", method="GET")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    body = json.load(e.value)
    assert e.value.code == 502 and body["error"]["type"] == "proxy_error"


# --------------------------------------------------------------------------- error sanitization & busy-phase cache bypass
def test_cache_stats_sanitizes_errors_and_unloaded(monkeypatch):
    monkeypatch.setitem(D._cache_last, "data", None)

    def raise_refused(url, timeout=3):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(D, "_get_json", raise_refused)
    c = D.cache_stats()
    assert c["available"] is False
    assert "<urlopen error" not in c["error"] and "connection refused" in c["error"]

    def raise_timeout(url, timeout=3):
        raise TimeoutError("timed out")

    monkeypatch.setattr(D, "_get_json", raise_timeout)
    c = D.cache_stats()
    assert c["available"] is False and "timed out" in c["error"]

    monkeypatch.setattr(D, "_get_json", lambda url, timeout=3: {"loaded": False, "detail": "raw"})
    c = D.cache_stats()
    assert c["available"] is False and "unloaded" in c["error"] and "{'loaded'" not in c["error"]

    monkeypatch.setattr(D, "_get_json", lambda url, timeout=3: {"unexpected": 42})
    c = D.cache_stats()
    assert c["available"] is False and "unexpected" not in c["error"]


@pytest.mark.parametrize("phase", ["prefilling", "decoding", "vision", "loading"])
def test_cache_stats_skips_endpoint_when_server_busy(monkeypatch, phase):
    monkeypatch.setitem(D._cache_last, "data", None)
    calls = []

    def fake_get(url, timeout=3):
        calls.append(url)
        return {"entries": 3, "used_mb": 1024.0, "budget_mb": 4096.0, "hits": 5, "reused_tokens": 5000, "ttl_s": 600}

    monkeypatch.setattr(D, "_get_json", fake_get)

    # Without prior snapshot: returns clean busy note without hitting /cache
    c = D.cache_stats({"online": True, "loaded": True, "phase": phase})
    assert calls == []
    assert c["available"] is False and c["busy"] is True and phase in c["error"]

    # Populate last snapshot while idle
    idle_c = D.cache_stats({"online": True, "loaded": True, "phase": "idle"})
    assert len(calls) == 1 and idle_c["available"] is True and idle_c["entries"] == 3

    # During busy phase: returns last snapshot marked stale, without hitting /cache again
    busy_c = D.cache_stats({"online": True, "loaded": True, "phase": phase})
    assert len(calls) == 1
    assert busy_c["available"] is True and busy_c["stale"] is True
    assert busy_c["entries"] == 3 and phase in busy_c["note"]


def test_cache_stats_clears_snapshot_when_unloaded(monkeypatch):
    monkeypatch.setitem(D._cache_last, "data", {"available": True, "entries": 2})
    calls = []
    monkeypatch.setattr(D, "_get_json", lambda url, timeout=3: calls.append(url))
    c = D.cache_stats({"online": True, "loaded": False, "phase": "unloaded"})
    assert calls == [] and c["available"] is False and "unloaded" in c["error"]
    assert D._cache_last["data"] is None


def test_dashboard_xdg_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SCORIA_LOG", raising=False)
    monkeypatch.delenv("SCORIA_CACHE_DIR", raising=False)
    args = D.build_parser().parse_args([])
    assert args.log == str(tmp_path / "state" / "scoria" / "serve-log.jsonl")
    assert args.cache_dir == ""


# --------------------------------------------------------------------------- regressions
def test_dashboard_server_daemon_threads():
    assert D.DashboardServer.daemon_threads is True
    assert "daemon_threads" not in D.H.__dict__


def test_gpu_sysfs_no_cards_returns_unavailable(monkeypatch):
    monkeypatch.setattr(D.glob, "glob", lambda pattern: [])
    res = D._gpu_sysfs()
    assert res["available"] is False


def test_gpu_rocm_picks_largest_vram_and_handles_empty(monkeypatch):
    class FakeRun:
        def __init__(self, out):
            self.stdout = json.dumps(out)

    monkeypatch.setattr(D.glob, "glob", lambda pattern: [])
    monkeypatch.setattr(D.subprocess, "run", lambda *a, **kw: FakeRun({}))
    assert D._gpu_rocm()["available"] is False

    rocm_out = {
        "card0": {"Card Series": "iGPU", "GPU use (%)": "10", "VRAM Total Memory (B)": str(512 * 2**20)},
        "card1": {"Card Series": "RX 7900 XTX", "GPU use (%)": "88", "VRAM Total Memory (B)": str(24 * 2**30),
                  "VRAM Total Used Memory (B)": str(12 * 2**30)},
    }
    monkeypatch.setattr(D.subprocess, "run", lambda *a, **kw: FakeRun(rocm_out))
    got = D._gpu_rocm()
    assert got["available"] is True and got["name"] == "RX 7900 XTX" and got["use"] == 88.0
    assert got["vram_total_gb"] == 24.0 and got["vram_used_gb"] == 12.0


def test_page_escapes_html_and_guards_render_speed():
    assert "const esc=" in D.PAGE
    assert "Number.isFinite(p.t)" in D.PAGE


def test_page_p0_and_p1_polish_markers():
    p = D.PAGE
    # 1. Donut SVG sizing & compact formatter
    assert "svg.donut-svg{width:180px;height:180px;flex-shrink:0}" in p
    assert 'class="donut-svg"' in p
    assert "const fmtCompact=" in p
    # 2. 6-card responsive KPI grid
    assert ".kpis{grid-template-columns:repeat(6,minmax(0,1fr))" in p
    # 4. VRAM button classes, no alert(), no hardcoded ~14s, inline error banner
    assert "alert(" not in p
    assert "~14s" not in p
    assert 'id="banner"' in p and ".btn:disabled{cursor:not-allowed;opacity:.55}" in p
    assert "vramBtnState" in p
    # 5. 1-point timeline guard & histogram bar width cap
    assert "if(span>0)" in p and "fmtAxisTime" in p
    assert "Math.min(bw-4,60)" in p
    # 6. Tooltips, idle display, LED pulse, visibility/pause toggle, table polish
    assert "<title>" in p
    assert "idle_unload_s" in p and "boxShadow" in p and "led.pulse" in p
    assert "visibilitychange" in p and "document.hidden" in p and 'id="btn-pause"' in p
    assert "tbody tr:hover" in p and ".tag.tool_calls" in p and ".tag.error" in p
    assert "overflow-wrap:anywhere" in p
    assert "r.prefill_ms!=null?f0(r.prefill_ms)+' ms':'—'" in p


def test_chat_and_dashboard_shared_header_position():
    import chat_ui

    brand = '<span class="brand"><img src="/favicon.svg" alt="" width="20" height="20"><b>scoria</b></span>'
    for page in (chat_ui.PAGE, D.PAGE):
        assert "<body>\n<header>" in page
        assert brand in page
        assert '<nav class="nav" aria-label="Views">' in page
        assert "padding:12px 18px" in page
        assert "min-height:54px" in page
    assert D.PAGE.index("<header>") < D.PAGE.index('<div class="wrap">')


def test_dashboard_telemetry_fixes(monkeypatch):
    # Labels for non-MTP drafters and Glimmer live GPU prefix rewind
    assert "spec accept rate" in D.PAGE and "MTP accept rate" not in D.PAGE
    assert "Live GPU prefix rewind" in D.PAGE

    # server_info refreshes /v1/models when backend `started` changes
    calls = []
    state = {"started": 100.0, "model": "model-a"}

    def fake_get(url, timeout=2):
        calls.append(url)
        if url.endswith("/health"):
            return {"status": "ok", "loaded": True, "phase": "idle", "started": state["started"]}
        return {"data": [{"id": state["model"]}]}

    monkeypatch.setattr(D, "_get_json", fake_get)
    monkeypatch.setitem(D._srv_cache, "t", 0.0)
    monkeypatch.setitem(D._srv_cache, "model_t", 0.0)
    monkeypatch.setitem(D._srv_cache, "started", None)
    monkeypatch.setitem(D._srv_cache, "data", None)

    assert D.server_info(force=True)["model"] == "model-a"
    state["started"], state["model"] = 200.0, "model-b"
    assert D.server_info(force=True)["model"] == "model-b"


def test_dashboard_follows_backend_log_path(http, tmp_path, monkeypatch):
    other_log = tmp_path / "external.jsonl"
    other_log.write_text(json.dumps(rec(150.0, prompt=2000, reused=500, tok_s=77.5)) + "\n")
    srv_state = {"online": True, "loaded": True, "phase": "idle", "phase_s": 1.0,
                 "phase_detail": {}, "backend": D.BE, "model": "ext-model",
                 "ctx": 65536, "last_load_s": 5.0, "idle_s": 1.0, "idle_unload_s": 0,
                 "started": 100.0, "log": str(other_log), "cache_dir": ""}
    monkeypatch.setattr(D, "server_info", lambda force=False: dict(srv_state))
    with urllib.request.urlopen(http + "/api/stats?window=restart", timeout=10) as r:
        d = json.load(r)
    assert d["log"] == str(other_log)
    assert d["agg"]["requests"] == 1
    assert d["recent"][0]["tok_s"] == 77.5

    # When backend goes offline, dashboard falls back to configured A.log
    srv_state["online"] = False
    srv_state["log"] = None
    with urllib.request.urlopen(http + "/api/stats?window=all", timeout=10) as r:
        d2 = json.load(r)
    assert d2["log"] == D.A.log
    assert d2["agg"]["requests"] == 3


def test_dashboard_falls_back_to_backend_logs_endpoint(http, monkeypatch):
    remote_path = "/nonexistent/remote/serve.jsonl"
    srv_state = {"online": True, "loaded": True, "phase": "idle", "phase_s": 1.0,
                 "phase_detail": {}, "backend": D.BE, "model": "ext-model",
                 "ctx": 65536, "last_load_s": 5.0, "idle_s": 1.0, "idle_unload_s": 0,
                 "started": 100.0, "log": remote_path, "cache_dir": ""}
    monkeypatch.setattr(D, "server_info", lambda force=False: dict(srv_state))

    def fake_get(url, timeout=2):
        if url.endswith("/logs"):
            return {"log": remote_path, "started": 100.0,
                    "records": [rec(120.0, prompt=800, reused=200, tok_s=64.0)]}
        raise urllib.error.URLError("unexpected")

    monkeypatch.setattr(D, "_get_json", fake_get)
    with urllib.request.urlopen(http + "/api/stats?window=restart", timeout=10) as r:
        d = json.load(r)
    assert d["log"] == remote_path
    assert d["agg"]["requests"] == 1
    assert d["recent"][0]["tok_s"] == 64.0
    assert d["agg"]["phases"]["think"] == 10


def test_ssd_stats_follows_backend_cache_dir(tmp_path, monkeypatch):
    d1 = tmp_path / "kv1"
    d2 = tmp_path / "kv2"
    mk_ssd(d1, snaps=[("a.sckv", 16)])
    mk_ssd(d2, snaps=[("b.sckv", 16), ("c.sckv", 16)])
    monkeypatch.setattr(D.A, "cache_dir", str(d1))
    monkeypatch.setattr(D.A, "ssd_ttl", 3600)
    monkeypatch.setitem(D._ssd_cache, "data", None)
    monkeypatch.setitem(D._ssd_cache, "dir", None)
    monkeypatch.setitem(D._ssd_cache, "t", 0.0)
    assert D.ssd_stats({"online": True, "cache_dir": str(d1)})["snapshots"] == 1
    # Switching backend cache_dir invalidates the cached scan immediately despite long TTL
    assert D.ssd_stats({"online": True, "cache_dir": str(d2)})["snapshots"] == 2
    assert D.ssd_stats({"online": False, "cache_dir": str(d2)})["snapshots"] == 1


def test_serve_health_and_logs_endpoint(tmp_path, monkeypatch):
    import serve as S

    log_path = tmp_path / "custom.jsonl"
    kv_path = tmp_path / "kv"
    monkeypatch.setattr(S, "A", S.build_parser().parse_args(
        ["--log", str(log_path), "--cache-dir", str(kv_path)]))
    monkeypatch.setattr(S, "RECENT_LOGS", S.deque(maxlen=2000))
    S.log({"t": 123.0, "prompt": 50, "text": "drop", "ids": [1, 2], "gen": [3]})
    assert len(S.RECENT_LOGS) == 1
    entry = S.RECENT_LOGS[0]
    assert entry["t"] == 123.0 and entry["prompt"] == 50
    for big in ("text", "ids", "gen"):
        assert big not in entry
    eng = S.Engine.__new__(S.Engine)
    eng.is_loaded = lambda: False
    eng.phase = "unloaded"
    eng.phase_since = 0.0
    eng.phase_detail = {}
    eng.ctx = 4096
    eng.last_used = 0.0
    eng.last_load_s = None
    st = eng.status()
    assert st["log"] == str(log_path)
    assert st["cache_dir"] == str(kv_path)

