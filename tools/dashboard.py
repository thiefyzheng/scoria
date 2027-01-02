#!/usr/bin/env python3
"""Live stats dashboard for a running scoria server.

Aggregates four sources into one JSON feed the browser polls every few seconds:
  * the request log written by serve.py  (per-request timings, decode speed, prefix hit rate, MTP acceptance)
  * the server's /cache endpoint         (prefix-cache residency, hits, budget utilisation right now)
  * the SSD prefix-cache directory       (--cache-dir: *.sckv snapshots + blocks/*.blk 512-token KV blocks)
  * rocm-smi                             (GPU utilisation, VRAM, temps, power, clocks, fan)

Self-contained: standard library only, no build step, no CDN. The page is one HTML file with
inline SVG charts. Degrades gracefully: server offline -> log + GPU still render; log missing ->
live cards still; no rocm-smi -> sysfs fallback. Importable without side effects (tests/py/test_dashboard.py).

usage: dashboard.py [--port 8095] [--host 127.0.0.1] [--backend http://127.0.0.1:8090] [--log FILE]
                    [--cache-dir DIR]
"""
import argparse, errno, glob, json, os, re, shutil, socket, subprocess, threading, time, urllib.error, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import chat_ui
    import paths
except ImportError:
    from tools import chat_ui, paths

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                    # .../scoria
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(ROOT))  # repo parent (models, refout, ...)

CACHE_BLK_TOK = 512  # tokens per content-addressed SSD KV block (scoria_serve.cpp CACHE_BLK_TOK)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Live stats dashboard for a running scoria server (GPU, prefix cache, SSD cache, and request log).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--port", type=int, default=8095, help="HTTP listen port for the dashboard UI")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    ap.add_argument("--backend", default="http://127.0.0.1:8090", help="base URL of the serve.py server")
    ap.add_argument("--log", default=paths.resolve_log_path(), help="serve.py request log (JSONL)")
    ap.add_argument("--cache-dir", default=paths.resolve_cache_dir(),
                    help="serve.py --cache-dir to report SSD prefix-cache usage for (default $SCORIA_CACHE_DIR or config)")
    ap.add_argument("--ssd-ttl", type=int, default=10, help="min seconds between SSD cache directory scans")
    ap.add_argument("--gpu-ttl", type=int, default=3, help="min seconds between rocm-smi calls")
    ap.add_argument("--no-gpu", action="store_true", help="do not probe the GPU")
    return ap


A = build_parser().parse_args([])  # defaults on import; __main__ re-parses sys.argv via configure()
BE = A.backend.rstrip("/")


# --------------------------------------------------------------------------- request log
class LogStore:
    """Append-only reader: parses each new line once, keeps only light fields (drops text/ids/gen)."""
    KEEP = ("t", "prompt", "reused", "prefilled", "prefill_ms", "reason", "n_gen",
            "decode_ms", "steps", "drafted", "accepted", "tok_s", "wall_s",
            "temp", "top_p", "top_k", "effort", "tool_calls")

    def __init__(self, path, cap=20000):
        self.path, self.cap = path, cap
        self.recs, self.off, self.buf, self.loaded = [], 0, b"", False
        self.lock = threading.Lock()

    @classmethod
    def normalize(cls, r):
        if not isinstance(r, dict):
            return None
        d = {k: r[k] for k in cls.KEEP if k in r}
        ph = r.get("phases") or {}
        d["think"] = ph.get("think", r.get("think", 0))
        d["content"] = ph.get("content", r.get("content", 0))
        d["tool"] = ph.get("tool", r.get("tool", 0))
        return d

    def set_path(self, path):
        with self.lock:
            if path != self.path:
                self.path = path
                self.recs, self.off, self.buf, self.loaded = [], 0, b"", False

    def refresh(self):
        with self.lock:
            try:
                size = os.path.getsize(self.path)
            except (FileNotFoundError, PermissionError, OSError):
                self.recs, self.off, self.buf, self.loaded = [], 0, b"", False
                return
            if size < self.off:                        # truncated / rotated -> reload
                self.off, self.buf, self.recs = 0, b"", []
            if size == self.off and self.loaded:       # nothing new
                return
            try:
                with open(self.path, "rb") as f:
                    f.seek(self.off)
                    self.buf += f.read()
                    self.off = f.tell()
            except (FileNotFoundError, PermissionError, OSError):
                self.recs, self.off, self.buf, self.loaded = [], 0, b"", False
                return
            parts = self.buf.split(b"\n")
            self.buf = parts.pop()                     # trailing partial line stays buffered
            for ln in parts:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                d = self.normalize(r)
                if d is not None:
                    self.recs.append(d)
            self.loaded = True
            if len(self.recs) > self.cap:
                self.recs = self.recs[-self.cap:]

    def snapshot(self):
        with self.lock:
            return list(self.recs)


LOG = LogStore(A.log)


# --------------------------------------------------------------------------- GPU
_num_re = re.compile(r"-?\d+(?:\.\d+)?")


def _num(x):
    m = _num_re.search(str(x)) if x is not None else None
    return float(m.group()) if m else None


def _vram_card():
    """(card_name, used, total) from the largest sysfs VRAM entry (the dGPU), or None."""
    best = None
    for tot_p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        try:
            total = int(open(tot_p).read().strip())
            if total <= 0:
                continue
            used = int(open(tot_p.replace("mem_info_vram_total", "mem_info_vram_used")).read().strip())
        except Exception:
            continue
        card = os.path.basename(os.path.dirname(os.path.dirname(tot_p)))
        if best is None or total > best[2]:
            best = (card, used, total)
    return best


def _vram_bytes():
    """(used, total) bytes from the largest sysfs VRAM entry (the dGPU)."""
    vc = _vram_card()
    return (vc[1], vc[2]) if vc else None


def _gpu_sysfs():
    vc = _vram_card()
    busy_paths = sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"))
    if not vc and not busy_paths:
        return {"available": False, "source": "sysfs", "error": "no GPU cards found"}
    out = {"available": True, "source": "sysfs", "name": "AMD GPU"}
    if vc:
        card, used, total = vc
        out.update(vram_used_gb=round(used / 2**30, 2), vram_total_gb=round(total / 2**30, 2),
                   vram_pct=round(100 * used / total, 1))
        p = f"/sys/class/drm/{card}/device/gpu_busy_percent"
        if os.path.exists(p):
            try:
                out["use"] = _num(open(p).read())
            except Exception:
                pass
    if "use" not in out:
        for p in busy_paths:
            try:
                out["use"] = _num(open(p).read())
                break
            except Exception:
                pass
    return out


def _gpu_rocm():
    flags = ["--showuse", "--showmemuse", "--showmeminfo", "vram", "--showtemp", "--showpower",
             "--showclocks", "--showfan", "--showproductname", "--json"]
    r = subprocess.run(["rocm-smi"] + flags, capture_output=True, text=True, timeout=5)
    d = json.loads(r.stdout)
    cards = [(k, v) for k, v in d.items() if k.startswith("card") and isinstance(v, dict)]
    if not cards:
        return {"available": False, "source": "rocm-smi", "error": "no GPU cards found"}
    vc = _vram_card()
    card = None
    best_vram = -1.0
    for _, v in cards:
        tot = _num(v.get("VRAM Total Memory (B)"))
        if tot is not None and tot > best_vram:
            best_vram, card = tot, v
    if card is None and vc:
        card = next((v for k, v in cards if k == vc[0]), None)
    if card is None:
        card = cards[0][1]
    out = {"available": True, "source": "rocm-smi"}
    g = lambda *keys: next((_num(card[k]) for k in keys if k in card), None)
    out["name"] = str(card.get("Card Series") or card.get("Card Model") or "AMD GPU").strip()
    out["use"] = g("GPU use (%)")
    out["vram_pct"] = g("GPU Memory Allocated (VRAM%)")
    out["mem_activity"] = g("GPU Memory Read/Write Activity (%)")
    out["temp_edge"] = g("Temperature (Sensor edge) (C)")
    out["temp_junction"] = g("Temperature (Sensor junction) (C)")
    out["temp_mem"] = g("Temperature (Sensor memory) (C)")
    out["power_w"] = g("Average Graphics Package Power (W)")
    out["fan_pct"] = g("Fan speed (%)")
    out["sclk"] = g("sclk clock speed:")
    out["mclk"] = g("mclk clock speed:")
    tot_b = g("VRAM Total Memory (B)")
    used_b = g("VRAM Total Used Memory (B)")
    if tot_b and used_b is not None:
        out.update(vram_used_gb=round(used_b / 2**30, 2), vram_total_gb=round(tot_b / 2**30, 2))
    elif vc:
        _, used, total = vc
        out.update(vram_used_gb=round(used / 2**30, 2), vram_total_gb=round(total / 2**30, 2))
    return out


_gpu_lock = threading.Lock()
_gpu_cache = {"t": 0.0, "data": None}


def gpu_stats():
    if A.no_gpu:
        return {"available": False, "error": "GPU probing disabled"}
    now = time.time()
    with _gpu_lock:
        if _gpu_cache["data"] is not None and now - _gpu_cache["t"] < A.gpu_ttl:
            return _gpu_cache["data"]
        try:
            data = _gpu_rocm()
            if not data.get("available"):
                raise RuntimeError(data.get("error") or "no GPU cards found")
        except Exception as e:
            try:
                data = _gpu_sysfs()
                if data.get("available"):
                    data["error"] = "rocm-smi unavailable (%s); sysfs fallback" % e
            except Exception as e2:
                data = {"available": False, "error": str(e2)}
        _gpu_cache["t"], _gpu_cache["data"] = now, data
        return data


# --------------------------------------------------------------------------- serve.py endpoints
def _get_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _ratio(num, den, nd=4):
    """num/den rounded, or None when the denominator is missing/zero."""
    return round(num / den, nd) if den else None


def cache_utilization(c):
    """Derive budget utilisation fields from a raw /cache reply (entries, used_mb, budget_mb, hits, reused_tokens).
    Returns a new dict; the input is not modified."""
    c = dict(c)
    used, budget = float(c.get("used_mb") or 0), float(c.get("budget_mb") or 0)
    entries, hits = int(c.get("entries") or 0), int(c.get("hits") or 0)
    c["util_pct"] = round(100 * used / budget, 1) if budget > 0 else None
    c["free_mb"] = round(max(0.0, budget - used), 1) if budget > 0 else None
    c["avg_entry_mb"] = round(used / entries, 2) if entries else None
    c["avg_reused_per_hit"] = round((c.get("reused_tokens") or 0) / hits, 1) if hits else None
    return c


def prefix_metrics(recs, window=50):
    """Prefix-cache hit rate from the request log. A request is a hit when it reused >= 1 cached prompt token.
    token_reuse is the fraction of all prompt tokens served from cache; recent_* covers the last `window` requests.
    saved_prefill_s estimates prefill time avoided at the observed overall prefill throughput."""
    n = len(recs)
    hits = sum(1 for r in recs if (r.get("reused") or 0) > 0)
    prompt = sum(r.get("prompt") or 0 for r in recs)
    reused = sum(r.get("reused") or 0 for r in recs)
    pf_tok = sum(r.get("prefilled") or 0 for r in recs)
    pf_ms = sum(r.get("prefill_ms") or 0 for r in recs)
    tail = sorted(recs, key=lambda r: r.get("t") or 0)[-window:] if window else []
    t_hits = sum(1 for r in tail if (r.get("reused") or 0) > 0)
    t_prompt = sum(r.get("prompt") or 0 for r in tail)
    tps = pf_tok / (pf_ms / 1000) if pf_ms and pf_tok else None
    return {"requests": n, "hits": hits, "misses": n - hits,
            "hit_rate": _ratio(hits, n), "token_reuse": _ratio(reused, prompt),
            "reused_tokens": reused, "prompt_tokens": prompt,
            "recent_n": len(tail), "recent_hit_rate": _ratio(t_hits, len(tail)),
            "recent_token_reuse": _ratio(sum(r.get("reused") or 0 for r in tail), t_prompt),
            "saved_prefill_s": round(reused / tps, 1) if tps else None}


def scan_ssd_cache(cache_dir):
    """Walk a scoria-serve --cache-dir: *.sckv snapshot files at the top level plus content-addressed 512-token KV
    blocks in blocks/<16 hex>.blk (shared between snapshots). Reports counts, bytes and filesystem headroom."""
    if not cache_dir:
        return {"available": False, "error": "no --cache-dir configured"}
    d = os.path.expanduser(cache_dir)
    if not os.path.isdir(d):
        return {"available": False, "dir": d, "error": "cache dir not found"}
    snaps = snap_b = blks = blk_b = 0
    newest = None
    for path, is_blk in [(p, False) for p in glob.glob(os.path.join(d, "*.sckv"))] + \
                        [(p, True) for p in glob.glob(os.path.join(d, "blocks", "*.blk"))]:
        if is_blk and len(os.path.basename(path)) != 20:      # 16 hex digits + ".blk"
            continue
        try:
            st = os.stat(path)
        except OSError:                                       # evicted between glob and stat
            continue
        if is_blk:
            blks, blk_b = blks + 1, blk_b + st.st_size
        else:
            snaps, snap_b = snaps + 1, snap_b + st.st_size
            newest = st.st_mtime if newest is None else max(newest, st.st_mtime)
    out = {"available": True, "dir": d, "snapshots": snaps, "blocks": blks,
           "snapshot_mb": round(snap_b / 2**20, 1), "block_mb": round(blk_b / 2**20, 1),
           "total_gb": round((snap_b + blk_b) / 2**30, 3), "block_tokens": blks * CACHE_BLK_TOK,
           "avg_block_mb": round(blk_b / blks / 2**20, 2) if blks else None, "newest_t": newest}
    try:
        du = shutil.disk_usage(d)
        out.update(fs_total_gb=round(du.total / 2**30, 1), fs_free_gb=round(du.free / 2**30, 1),
                   fs_used_pct=round(100 * du.used / du.total, 1) if du.total else None)
    except OSError:
        pass
    return out


_ssd_lock = threading.Lock()
_ssd_cache = {"t": 0.0, "dir": None, "data": None}


def ssd_stats(srv=None):
    target_dir = (srv.get("cache_dir") or A.cache_dir) if (srv and srv.get("online")) else A.cache_dir
    now = time.time()
    with _ssd_lock:
        if _ssd_cache["data"] is None or _ssd_cache.get("dir") != target_dir or now - _ssd_cache["t"] >= A.ssd_ttl:
            _ssd_cache["t"], _ssd_cache["dir"], _ssd_cache["data"] = now, target_dir, scan_ssd_cache(target_dir)
        return _ssd_cache["data"]


BUSY_PHASES = ("prefilling", "decoding", "vision", "loading")
_cache_lock = threading.Lock()
_cache_last = {"data": None}


def _clean_backend_error(e):
    """Map raw urllib/socket/HTTP errors to concise user-facing messages."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = json.loads(e.read().decode("utf-8", "replace"))
            if isinstance(body, dict) and isinstance(body.get("error"), str) and body["error"].strip():
                return body["error"].strip()
        except Exception:
            pass
        return "server error (HTTP %d)" % e.code
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
        return "engine busy (request timed out)"
    if isinstance(reason, ConnectionRefusedError) or getattr(reason, "errno", None) == errno.ECONNREFUSED or \
            "connection refused" in str(reason).lower():
        return "server offline (connection refused)"
    if isinstance(reason, (ConnectionResetError, BrokenPipeError)) or \
            "connection reset" in str(reason).lower() or "remote end closed" in str(reason).lower():
        return "connection closed by server"
    if isinstance(reason, socket.gaierror):
        return "server host unreachable"
    if isinstance(e, urllib.error.URLError):
        return "server unreachable"
    return "backend request failed"


def cache_stats(srv=None):
    if srv is not None:
        if not srv.get("online"):
            return {"available": False, "error": "server offline"}
        phase = srv.get("phase")
        if phase in BUSY_PHASES:
            with _cache_lock:
                prev = _cache_last["data"]
            if prev is not None:
                snap = dict(prev)
                snap["stale"] = True
                snap["note"] = "cached during %s" % phase
                return snap
            return {"available": False, "busy": True, "error": "engine busy (%s)" % phase}
        if phase == "unloaded" or srv.get("loaded") is False:
            with _cache_lock:
                _cache_last["data"] = None
            return {"available": False, "error": "model unloaded (VRAM free)"}
    try:
        c = _get_json(BE + "/cache", timeout=2.5)
        if isinstance(c, dict) and "entries" in c:
            c = cache_utilization(c)
            c["available"] = True
            with _cache_lock:
                _cache_last["data"] = dict(c)
            return c
        if isinstance(c, dict):
            if c.get("loaded") is False or c.get("phase") == "unloaded" or c.get("status") == "unloaded":
                with _cache_lock:
                    _cache_last["data"] = None
                return {"available": False, "error": "model unloaded (VRAM free)"}
            if isinstance(c.get("error"), str) and c["error"].strip():
                return {"available": False, "error": c["error"].strip()}
        return {"available": False, "error": "cache stats unavailable"}
    except Exception as e:
        return {"available": False, "error": _clean_backend_error(e)}


_srv_lock = threading.Lock()
_srv_cache = {"t": 0.0, "model_t": 0.0, "started": None, "data": None}


def _post_json(url, timeout=60):
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def server_info(force=False):
    now = time.time()
    with _srv_lock:
        if not force and _srv_cache["data"] is not None and now - _srv_cache["t"] < 0.5:
            return _srv_cache["data"]
        online, loaded, model, ctx, last_load_s, idle_s, idle_unload_s = False, None, None, None, None, None, 0
        started = None
        log_path = None
        cache_dir = None
        phase, phase_s, phase_detail = "offline", None, {}
        try:
            h = _get_json(BE + "/health", timeout=2)
            online = h.get("status") == "ok"
            loaded = h.get("loaded", True) if online else False
            phase = h.get("phase") or ("idle" if loaded else "unloaded")
            phase_s = h.get("phase_s")
            phase_detail = h.get("phase_detail") or {}
            ctx = h.get("ctx")
            last_load_s = h.get("last_load_s")
            idle_s = h.get("idle_s")
            idle_unload_s = h.get("idle_unload_s", 0)
            started = h.get("started")
            log_path = h.get("log")
            cache_dir = h.get("cache_dir")
        except Exception:
            pass
        if online:
            prev = _srv_cache["data"]
            prev_model = prev.get("model") if prev else None
            need_model = (not prev_model
                          or started != _srv_cache.get("started")
                          or now - _srv_cache.get("model_t", 0.0) >= 10.0)
            if need_model:
                try:
                    model = (_get_json(BE + "/v1/models", timeout=2).get("data") or [{}])[0].get("id")
                    _srv_cache["model_t"] = now
                    _srv_cache["started"] = started
                except Exception:
                    model = prev_model
            else:
                model = prev_model
        data = {"online": online, "loaded": loaded, "phase": phase, "phase_s": phase_s,
                "phase_detail": phase_detail, "backend": BE, "model": model,
                "ctx": ctx, "last_load_s": last_load_s, "idle_s": idle_s, "idle_unload_s": idle_unload_s,
                "started": started, "log": log_path, "cache_dir": cache_dir}
        _srv_cache["t"], _srv_cache["data"] = now, data
        return data


def resolve_log_records(srv):
    """Tail the backend's active log file when online and readable; fall back to GET /logs if missing/unreadable."""
    active_log = srv["log"] if (srv and srv.get("online") and srv.get("log")) else A.log
    LOG.set_path(active_log)
    LOG.refresh()
    if LOG.loaded:
        return active_log, LOG.snapshot()
    if srv and srv.get("online"):
        try:
            data = _get_json(BE + "/logs", timeout=2)
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                norm = [d for r in data["records"] if (d := LogStore.normalize(r)) is not None]
                return data.get("log") or active_log, norm
        except Exception:
            pass
    return active_log, []


# --------------------------------------------------------------------------- aggregation
def _pct(vals, p):
    if not vals:
        return None
    v = sorted(vals)
    i = int(round(p / 100 * (len(v) - 1)))
    return v[max(0, min(len(v) - 1, i))]


def decode_tps(r):
    """A record's decode speed, or None when it has none to speak of: a request that generated a single token (or none)
    logs decode_ms 0, and its tok_s (1 / 0 ms) is a placeholder, not a speed."""
    v = r.get("tok_s")
    if not isinstance(v, (int, float)) or (r.get("n_gen") or 0) < 2:
        return None
    if r.get("decode_ms") is not None and not r["decode_ms"] > 0:
        return None
    return v


def filter_records(recs, window="all", now=None, started=None):
    """Filter request records by stats window: '50', '200', '24h', 'restart' (since the server started), or 'all'."""
    if not recs or window in (None, "", "all"):
        return recs
    ordered = sorted(recs, key=lambda r: r.get("t") or 0)
    if window == "restart":
        return [r for r in ordered if (r.get("t") or 0) >= started] if started else ordered
    if window == "50":
        return ordered[-50:]
    if window == "200":
        return ordered[-200:]
    if window == "24h":
        cutoff = (time.time() if now is None else now) - 86400
        return [r for r in ordered if (r.get("t") or 0) >= cutoff]
    return recs


def aggregate(recs):
    now = time.time()

    def S(k):
        return sum((r.get(k) or 0) for r in recs)

    agg = {
        "requests": len(recs),
        "total_prompt": S("prompt"), "total_gen": S("n_gen"),
        "total_reused": S("reused"), "total_prefilled": S("prefilled"),
        "total_drafted": S("drafted"), "total_accepted": S("accepted"),
        "total_tool_calls": S("tool_calls"),
        "phases": {"think": S("think"), "content": S("content"), "tool": S("tool")},
    }
    agg["accept_rate"] = (agg["total_accepted"] / agg["total_drafted"]) if agg["total_drafted"] else None
    agg["cache_reuse"] = (agg["total_reused"] / agg["total_prompt"]) if agg["total_prompt"] else None
    steps = S("steps")
    agg["avg_gen_per_step"] = (agg["total_gen"] / steps) if steps else None

    tok = [v for v in map(decode_tps, recs) if v is not None]
    agg["tok_s"] = {"avg": round(sum(tok) / len(tok), 1) if tok else None,
                    "med": _pct(tok, 50), "p90": _pct(tok, 90),
                    "best": round(max(tok), 1) if tok else None,
                    "worst": min(tok) if tok else None}

    pf = [r["prefilled"] / (r["prefill_ms"] / 1000) for r in recs
          if r.get("prefill_ms") and r.get("prefilled")]
    tot_ms = sum(r.get("prefill_ms") or 0 for r in recs)
    big_recs = [r for r in recs if (r.get("prefilled") or 0) >= 256 and (r.get("prefill_ms") or 0) > 0]
    big_tok = sum(r.get("prefilled") or 0 for r in big_recs)
    big_ms = sum(r.get("prefill_ms") or 0 for r in big_recs)
    agg["prefill_tps"] = {"overall": round(agg["total_prefilled"] / (tot_ms / 1000), 1) if tot_ms else None,
                          "large": round(big_tok / (big_ms / 1000), 1) if big_ms else None,
                          "large_n": len(big_recs),
                          "avg": round(sum(pf) / len(pf), 1) if pf else None,
                          "best": round(max(pf), 1) if pf else None}

    reasons, efforts = {}, {}
    for r in recs:
        reasons[r.get("reason") or "?"] = reasons.get(r.get("reason") or "?", 0) + 1
        e = r.get("effort") or "?"
        efforts[e] = efforts.get(e, 0) + 1
    agg["reasons"], agg["efforts"] = reasons, efforts

    last24 = [r for r in recs if (r.get("t") or 0) >= now - 86400]
    lt = [v for v in map(decode_tps, last24) if v is not None]
    agg["h24"] = {"n": len(last24), "gen": sum(r.get("n_gen") or 0 for r in last24),
                  "avg_tok_s": round(sum(lt) / len(lt), 1) if lt else None}

    hist = {"labels": [], "counts": [], "unit": "tok/s", "bw": None}
    if tok:
        lo, hi = min(tok), max(tok)
        n_bins = 12 if hi > lo else 1
        bw = (hi - lo) / n_bins if n_bins > 1 else 1.0
        counts = [0] * n_bins
        for v in tok:
            i = int((v - lo) / bw) if bw else 0
            counts[max(0, min(n_bins - 1, i))] += 1
        hist.update(labels=[round(lo + i * bw) for i in range(n_bins)], counts=counts, bw=round(bw, 1))

    tl = sorted(recs, key=lambda r: r.get("t") or 0)[-150:]
    timeline = []
    for r in tl:
        pr, dr = r.get("prompt") or 0, r.get("drafted") or 0
        timeline.append({"t": r.get("t"), "tok_s": decode_tps(r), "gen": r.get("n_gen"),
                         "reuse": round((r.get("reused") or 0) / pr, 4) if pr else 0,
                         "accept": round((r.get("accepted") or 0) / dr, 3) if dr else None})

    recent = []
    for r in sorted(recs, key=lambda r: r.get("t") or 0, reverse=True)[:25]:
        dr = r.get("drafted") or 0
        recent.append({"t": r.get("t"), "prompt": r.get("prompt"), "reused": r.get("reused"),
                       "prefilled": r.get("prefilled"), "prefill_ms": r.get("prefill_ms"),
                       "n_gen": r.get("n_gen"), "tok_s": decode_tps(r), "steps": r.get("steps"),
                       "accept": round((r.get("accepted") or 0) / dr, 3) if dr else None,
                       "tool_calls": r.get("tool_calls"), "effort": r.get("effort"),
                       "reason": r.get("reason"), "wall_s": r.get("wall_s")})

    return agg, hist, timeline, recent


# --------------------------------------------------------------------------- page
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>scoria · stats</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root{color-scheme:dark;--bg:#0e1013;--card:#14171c;--panel:#14171c;--panel2:#0a0c0f;--rule:#252a33;--bd:#252a33;--line:#252a33;
--txt:#d8dde4;--fg:#d8dde4;--mute:#858e9b;--muted:#858e9b;--red:#e03e2d;--acc:#e03e2d;--amber:#f59e0b;--blue:#58a6ff;
--green:#63c78a;--purple:#b085f5;--orange:#f97316;--warn:#f59e0b;--bad:#e03e2d;
--mono:'JetBrains Mono','Adwaita Mono','IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
--sans:'IBM Plex Sans',system-ui,-apple-system,Segoe UI,sans-serif}
*{box-sizing:border-box}
html{background:var(--bg);color:var(--txt)}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:1180px;margin:0 auto;padding:18px 20px 56px}
header{display:flex;gap:12px;align-items:center;padding:12px 18px;border-bottom:1px solid var(--bd);background:var(--card);flex-wrap:wrap;min-height:54px}
.brand{display:inline-flex;align-items:center;gap:8px;font:700 17px/1 var(--mono);letter-spacing:.02em;color:#f3f6fa}
.brand img{display:block}
.nav{display:inline-flex;gap:0;font:12.5px/1 var(--mono)}
.nav a{color:var(--muted);text-decoration:none;padding:5px 10px;border:1px solid var(--bd);background:var(--bg)}
.nav a+a{border-left:none}
.nav a:hover{color:var(--txt);border-color:#485161}
.nav a.on{color:#fff;border-color:var(--red);background:#1b1314}
.status{display:flex;align-items:center;gap:7px;font:12.5px/1.2 var(--mono);color:var(--mute)}
.led{width:9px;height:9px;border-radius:50%;background:var(--bad);transition:background .2s,box-shadow .2s}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.55;transform:scale(1.18)}}
.led.pulse{animation:pulse 1.4s ease-in-out infinite}
.hdr-right{display:flex;align-items:center;gap:10px;margin-left:auto}
#updated{color:var(--mute);font:12px/1 var(--mono)}
#updated.stale{color:var(--warn);font-weight:600}
.btn{background:var(--card);color:var(--fg);border:1px solid var(--bd);padding:6px 12px;font:12.5px/1.2 var(--mono);cursor:pointer;transition:background .15s,border-color .15s,opacity .15s}
.btn:hover:not(:disabled){background:#1b2028;border-color:#485161;color:#fff}
.btn:focus-visible{outline:2px solid var(--red);outline-offset:2px}
.btn:disabled{cursor:not-allowed;opacity:.55}
.btn.warn{border-color:var(--warn)}
.btn.warn:hover:not(:disabled){background:#241c0d;border-color:var(--warn)}
.btn.ok{border-color:var(--green)}
.btn.ok:hover:not(:disabled){background:#12241b;border-color:var(--green)}
.btn.sm{padding:4px 9px;font-size:12px}
.btn.full{width:100%;padding:7px 12px}
.sel{background:var(--card);border:1px solid var(--bd);color:var(--txt);padding:4px 7px;font:12px/1.2 var(--mono);cursor:pointer}
.sel:hover{border-color:#485161}
.banner{display:flex;align-items:center;justify-content:space-between;gap:12px;background:#241214;border:1px solid var(--red);color:#ffb4ae;padding:9px 14px;margin-bottom:14px;font:13px/1.4 var(--mono)}
.banner-x{background:none;border:none;color:inherit;font-size:18px;line-height:1;cursor:pointer;padding:0 4px;opacity:.8}
.banner-x:hover{opacity:1}
.grid{display:grid;gap:14px}
.kpis{grid-template-columns:repeat(6,minmax(0,1fr));margin-bottom:14px}
@media(max-width:960px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:560px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
.cards{grid-template-columns:repeat(auto-fit,minmax(260px,1fr));margin-bottom:14px}
.charts{grid-template-columns:1fr 1fr}
@media(max-width:840px){.charts{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bd);padding:14px 16px}
.card h2{margin:0 0 10px;font:600 12px/1.2 var(--mono);text-transform:uppercase;letter-spacing:.08em;color:var(--mute);padding-bottom:6px;border-bottom:1px solid var(--bd)}
.card h2::before{content:"// ";color:var(--red)}
.kpi{background:var(--card);border:1px solid var(--bd);padding:12px 14px}
.kpi .v{font:700 22px/1.15 var(--mono);font-variant-numeric:tabular-nums;color:#f3f6fa}
.kpi .v small{font-size:12px;color:var(--mute);font-weight:500}
.kpi .l{color:var(--mute);font:12px/1.3 var(--mono);margin-top:4px}
.kpi .s{color:var(--mute);font:11px/1.35 var(--mono);margin-top:3px}
.row{display:flex;justify-content:space-between;gap:10px;padding:3px 0;font:13px/1.45 var(--mono);font-variant-numeric:tabular-nums}
.row .k{color:var(--muted)}
.row .v{font-weight:560;color:#edf1f7}
.bar{height:6px;background:var(--panel2);border:1px solid var(--bd);overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%}
.big{font:700 26px/1.15 var(--mono);font-variant-numeric:tabular-nums;color:#f3f6fa}
.sub{color:var(--muted);font:12px/1.4 var(--mono)}
.path{overflow-wrap:anywhere;word-break:break-word}
svg{display:block;width:100%;height:auto}
svg.donut-svg{width:180px;height:180px;flex-shrink:0}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font:12px/1.3 var(--mono);color:var(--muted)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:10px;height:10px;display:inline-block}
table{width:100%;border-collapse:collapse;font:12.5px/1.45 var(--mono);font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--bd);white-space:nowrap}
th{color:var(--mute);font-weight:600;text-transform:uppercase;font-size:11px;letter-spacing:.05em}
td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:rgba(255,255,255,.03)}
tbody tr:last-child td{border-bottom:none}
.tag{padding:1px 6px;font:11px/1.3 var(--mono);border:1px solid var(--bd);background:var(--bg);color:var(--muted)}
.tag.stop{color:var(--green);border-color:#234a35}
.tag.length{color:var(--warn);border-color:#573c12}
.tag.tool_calls{color:var(--blue);border-color:#234063}
.tag.error{color:var(--bad);border-color:#632420}
.foot{color:var(--muted);font:11.5px/1.4 var(--mono);margin-top:22px;padding-top:12px;border-top:1px solid var(--bd);text-align:center}
</style></head><body>
<header>
  <span class="brand"><img src="/favicon.svg" alt="" width="20" height="20"><b>scoria</b></span>
  <nav class="nav" aria-label="Views"><a href="/">Chat</a><a href="/dashboard" class="on">Dashboard</a></nav>
  <div class="status"><span class="led" id="led"></span><span id="srv">checking…</span></div>
  <button id="btn-vram" type="button" class="btn" onclick="toggleModel()" style="display:none"></button>
  <div class="hdr-right">
    <select id="sel-win" class="sel" aria-label="Stats window" onchange="changePrefs()">
      <option value="restart">Since restart</option>
      <option value="50">Last 50</option>
      <option value="200">Last 200</option>
      <option value="24h">Last 24h</option>
      <option value="all">All time</option>
    </select>
    <select id="sel-pf" class="sel" aria-label="Prefill metric" onchange="changePrefs()">
      <option value="large">Prefill: &ge;256 tok</option>
      <option value="overall">Prefill: all deltas</option>
    </select>
    <span id="updated"></span>
    <button id="btn-pause" type="button" class="btn sm" onclick="togglePause()" aria-pressed="false">Pause</button>
  </div>
</header>
<div class="wrap">
<div id="banner" class="banner" role="alert" style="display:none"><span id="banner-msg"></span><button type="button" class="banner-x" onclick="hideBanner()" aria-label="Dismiss">&times;</button></div>

<div class="grid kpis" id="kpis"></div>

<div class="grid cards">
  <div class="card" id="c-gpu"><h2>GPU</h2><div class="sub">probing…</div></div>
  <div class="card" id="c-cache"><h2>Prefix cache</h2><div class="sub">—</div></div>
  <div class="card" id="c-ssd"><h2>SSD block cache</h2><div class="sub">—</div></div>
  <div class="card" id="c-server"><h2>Server</h2><div class="sub">—</div></div>
</div>

<div class="grid charts" style="margin-bottom:14px">
  <div class="card"><h2>Decode speed &amp; cache reuse — last 150 requests</h2><div id="ch-speed"></div>
    <div class="legend"><span><i class="sw" style="background:var(--amber)"></i>tok/s (left)</span>
    <span><i class="sw" style="background:var(--blue)"></i>prefix reused % (right)</span></div></div>
  <div class="card"><h2>Decode speed distribution</h2><div id="ch-hist"></div><div class="sub" id="hist-note" style="margin-top:8px"></div></div>
</div>

<div class="grid charts" style="margin-bottom:14px">
  <div class="card"><h2>Output tokens by phase</h2><div id="ch-phase"></div></div>
  <div class="card"><h2>Speculative decoding (MTP)</h2><div id="ch-mtp"></div></div>
</div>

<div class="card"><h2>Recent requests</h2><div style="overflow-x:auto"><table id="tbl"></table></div></div>
<div class="foot path">auto-refresh 2 s · <span id="src"></span></div>
</div>
<script>
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>n==null?'—':Number(n).toLocaleString('en-US',{maximumFractionDigits:0});
const fmtCompact=n=>{if(n==null)return '—';const v=Number(n),a=Math.abs(v);
  if(a>=1e9)return (v/1e9).toFixed(1).replace(/\.0$/,'')+'B';
  if(a>=1e6)return (v/1e6).toFixed(1).replace(/\.0$/,'')+'M';
  if(a>=1e3)return (v/1e3).toFixed(1).replace(/\.0$/,'')+'k';
  return fmt(v);};
const f1=n=>n==null?'—':Number(n).toFixed(1);
const f0=n=>n==null?'—':Math.round(Number(n)).toString();
const pctv=n=>n==null?'—':Math.round(n*100)+'%';
const fmtDur=s=>{if(s==null)return '—';const n=Math.max(0,Math.round(Number(s)));
  if(n<60)return n+'s';if(n<3600)return Math.floor(n/60)+'m '+(n%60)+'s';
  return Math.floor(n/3600)+'h '+Math.floor((n%3600)/60)+'m';};
const fmtAxisTime=(t,span)=>{const d=new Date(t*1000),p=x=>String(x).padStart(2,'0');
  if(span>86400)return (d.getMonth()+1)+'/'+d.getDate()+' '+p(d.getHours())+':'+p(d.getMinutes());
  if(span<600)return p(d.getHours())+':'+p(d.getMinutes())+':'+p(d.getSeconds());
  return p(d.getHours())+':'+p(d.getMinutes());};
const clock=t=>t?new Date(t*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'}):'—';
const AMBER='#f59e0b',BLUE='#58a6ff',GREEN='#63c78a',PURPLE='#b085f5',ORANGE='#f97316',GRID='#252a33',MUTE='#858e9b';
const ACTIVE_PHASES=new Set(['prefilling','decoding','vision']);

let _busy=false,_switching=false,_paused=false,_lastSrv=null,_lastData=null;
let _win=(()=>{try{return localStorage.getItem('scoria_dash_win')||'restart';}catch{return 'restart';}})();
let _pfMode=(()=>{try{return localStorage.getItem('scoria_dash_pf')||'large';}catch{return 'large';}})();

function changePrefs(){
  _win=$('#sel-win').value;
  _pfMode=$('#sel-pf').value;
  try{localStorage.setItem('scoria_dash_win',_win);localStorage.setItem('scoria_dash_pf',_pfMode);}catch{}
  load();
}

function showBanner(msg){$('#banner-msg').textContent=msg;$('#banner').style.display='flex';}
function hideBanner(){$('#banner').style.display='none';$('#banner-msg').textContent='';}

function togglePause(){
  _paused=!_paused;
  const b=$('#btn-pause');
  b.textContent=_paused?'Resume':'Pause';
  b.setAttribute('aria-pressed',_paused?'true':'false');
  if(_paused){$('#updated').classList.add('stale');$('#updated').textContent='paused';}
  else{load();}
}

async function load(){
  if(_busy)return;_busy=true;
  try{
    const r=await fetch('/api/stats?window='+encodeURIComponent(_win),{cache:'no-store'});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const d=await r.json();
    _lastData=d;
    render(d);
    const u=$('#updated');
    if(_paused){u.classList.add('stale');u.textContent='paused';}
    else{u.classList.remove('stale');u.textContent='updated '+clock(d.now);u.removeAttribute('title');}
  }catch(e){
    const u=$('#updated');
    u.classList.add('stale');
    u.textContent='stale · update failed';
    u.title=String(e);
  }finally{_busy=false;}
}

function vramBtnState(sv,full){
  const loadLbl=sv&&sv.last_load_s!=null?'Loading (~'+f0(sv.last_load_s)+'s)…':'Loading…';
  const base='btn'+(full?' full':'');
  if(_switching)return {disabled:true,cls:base,text:_switching==='unload'?'Unloading…':loadLbl,title:''};
  if(sv.phase==='loading')return {disabled:true,cls:base,text:loadLbl,title:'Model is currently loading'};
  if(ACTIVE_PHASES.has(sv.phase))return {disabled:true,cls:base+' warn',
    text:full?'Busy ('+sv.phase+') — cannot unload':'Busy ('+sv.phase+')',
    title:'Wait for active generation to finish before unloading'};
  if(sv.loaded)return {disabled:false,cls:base+' warn',text:full?'Unload Model (Free VRAM)':'Unload VRAM',title:''};
  return {disabled:false,cls:base+' ok',text:full?'Reload Model into VRAM':'Reload Model',title:''};
}

async function toggleModel(){
  if(_switching||!_lastSrv||!_lastSrv.online)return;
  if(_lastSrv.phase==='loading'||ACTIVE_PHASES.has(_lastSrv.phase))return;
  hideBanner();
  const wantUnload=!!_lastSrv.loaded;
  _switching=wantUnload?'unload':'load';
  const st=vramBtnState(_lastSrv,false);
  const b=$('#btn-vram');
  b.className=st.cls;b.disabled=true;b.textContent=st.text;
  renderServer(_lastSrv);
  try{
    const r=await fetch(wantUnload?'/api/unload':'/api/load',{method:'POST'});
    let j={};try{j=await r.json();}catch(_){}
    if(!r.ok)showBanner((wantUnload?'Unload':'Reload')+' failed: '+(j.error||'HTTP '+r.status));
  }catch(e){showBanner('Request failed: '+(e&&e.message?e.message:e));}
  finally{_switching=false;await load();}
}

function phaseMeta(sv){
  if(!sv||!sv.online)return {label:'offline',color:'var(--bad)',detail:''};
  const p=sv.phase||(sv.loaded?'idle':'unloaded'),dt=sv.phase_detail||{},el=sv.phase_s!=null?f1(sv.phase_s)+'s':'';
  if(p==='prefilling')return {label:'prefilling',color:BLUE,detail:(dt.prompt?fmt(dt.prompt)+' tok · ':'')+el};
  if(p==='decoding')return {label:'decoding',color:AMBER,detail:(dt.gen!=null?fmt(dt.gen)+' tok · ':'')+el};
  if(p==='vision')return {label:'vision',color:PURPLE,detail:(dt.images?(dt.done!=null?dt.done+'/'+dt.images:dt.images)+' img · ':'')+el};
  if(p==='loading')return {label:'loading',color:BLUE,detail:el};
  if(p==='unloaded')return {label:'unloaded (VRAM free)',color:'var(--warn)',detail:''};
  return {label:'idle',color:GREEN,detail:''};
}

function render(d){
  const a=d.agg,sv=d.server;
  _lastSrv=sv;
  const pm=phaseMeta(sv);
  const led=$('#led');
  const pulsing=sv.online&&(ACTIVE_PHASES.has(sv.phase)||sv.phase==='loading');
  led.className='led'+(pulsing?' pulse':'');
  led.style.background=pm.color;
  led.style.boxShadow=sv.online?'0 0 8px '+pm.color:'none';
  $('#srv').textContent=sv.online?(pm.label+(pm.detail?' ('+pm.detail+')':'')+' · '+(sv.model||'')):('server offline · '+sv.backend.replace(/^https?:\/\//,''));
  const b=$('#btn-vram');
  if(sv.online){
    const st=vramBtnState(sv,false);
    b.style.display='';b.className=st.cls;b.disabled=st.disabled;b.textContent=st.text;
    if(st.title)b.title=st.title;else b.removeAttribute('title');
  }else{b.style.display='none';}
  $('#src').textContent='log '+d.log+(d.gpu&&d.gpu.source?' · '+d.gpu.source:'');
  const p=d.prefix||{};
  const pfVal=_pfMode==='large'?(a.prefill_tps.large!=null?a.prefill_tps.large:a.prefill_tps.overall):a.prefill_tps.overall;
  const pfLbl=_pfMode==='large'?'prefill (&ge;256 tok)':'prefill (all deltas)';
  const pfSub=_pfMode==='large'
    ?('best '+f0(a.prefill_tps.best)+' · all deltas '+f0(a.prefill_tps.overall)+' ('+fmt(a.prefill_tps.large_n)+' large)')
    :('best '+f0(a.prefill_tps.best)+' · &ge;256 tok '+f0(a.prefill_tps.large)+' tok/s');
  const winTag=d.window==='restart'?('since restart · '+fmt(d.total_logged)+' logged'):d.window&&d.window!=='all'?('window '+d.window+' of '+fmt(d.total_logged)):(fmt(a.h24.n)+' in last 24 h');
  $('#kpis').innerHTML=
    kpi(fmt(a.requests),'requests','<div class="s">'+winTag+'</div>')+
    kpi(fmt(a.total_gen),'tokens generated','<div class="s">'+fmt(a.total_prompt)+' prompt tokens</div>')+
    kpi(f1(a.tok_s.avg)+' <small>tok/s</small>','avg decode speed','<div class="s">best '+f1(a.tok_s.best)+' · med '+f1(a.tok_s.med)+' · p90 '+f1(a.tok_s.p90)+'</div>')+
    kpi(f0(pfVal)+' <small>tok/s</small>',pfLbl,'<div class="s">'+pfSub+'</div>')+
    kpi(pctv(a.accept_rate),'spec accept rate','<div class="s">'+fmt(a.total_accepted)+' of '+fmt(a.total_drafted)+' drafted</div>')+
    kpi(pctv(a.cache_reuse),'prefix reuse','<div class="s">prefix hit rate '+pctv(p.hit_rate)+' (last '+fmt(p.recent_n)+': '+pctv(p.recent_hit_rate)+')</div>');
  renderGpu(d.gpu);renderCache(d.cache,d.prefix);renderSsd(d.ssd);renderServer(sv);
  renderSpeed(d.timeline);renderHist(d.hist);renderPhase(a.phases);renderMtp(a);renderTable(d.recent);
}
function kpi(v,l,s){return '<div class="kpi"><div class="v">'+v+'</div><div class="l">'+l+'</div>'+(s||'')+'</div>'}
function row(k,v){return '<div class="row"><span class="k">'+k+'</span><span class="v">'+v+'</span></div>'}
function empty(w,h,msg){return `<svg viewBox="0 0 ${w} ${h}"><text x="${w/2}" y="${h/2}" fill="${MUTE}" font-size="13" text-anchor="middle">${esc(msg||'no data yet')}</text></svg>`}

function renderGpu(g){
  const el=$('#c-gpu');
  if(!g||!g.available){el.innerHTML='<h2>GPU</h2><div class="sub">'+esc((g&&g.error)||'unavailable')+'</div>';return}
  let h='<h2>GPU</h2><div class="big">'+(g.use!=null?f0(g.use)+'<small style="font-size:14px;color:var(--mute)">% busy</small>':'—')+'</div>';
  if(g.vram_pct!=null){
    const col=g.vram_pct>92?'var(--bad)':g.vram_pct>75?'var(--warn)':AMBER;
    h+='<div class="bar"><i style="width:'+Math.min(100,g.vram_pct)+'%;background:'+col+'"></i></div>'+
       '<div class="sub" style="margin-top:4px">VRAM '+f1(g.vram_pct)+'%'+(g.vram_used_gb!=null?' · '+f1(g.vram_used_gb)+' / '+f1(g.vram_total_gb)+' GB':'')+'</div>';
  }
  h+='<div style="margin-top:8px">';
  if(g.temp_edge!=null)h+=row('Temp edge / junction',f0(g.temp_edge)+'°C / '+f0(g.temp_junction)+'°C');
  if(g.power_w!=null)h+=row('Power',f0(g.power_w)+' W');
  if(g.fan_pct!=null)h+=row('Fan',f0(g.fan_pct)+'%');
  if(g.sclk!=null)h+=row('Clock SCLK / MCLK',f0(g.sclk)+' / '+f0(g.mclk)+' MHz');
  if(g.mem_activity!=null)h+=row('Mem activity',f0(g.mem_activity)+'%');
  h+='</div><div class="sub" style="margin-top:6px">'+esc(g.name||'')+'</div>';
  el.innerHTML=h;
}

function renderCache(c,p){
  const el=$('#c-cache');
  const hr=p&&p.requests?row('Hit rate (log)',pctv(p.hit_rate)+' · '+fmt(p.hits)+' / '+fmt(p.requests)+' req')+
    (p.saved_prefill_s!=null?row('Prefill avoided','~'+f1(p.saved_prefill_s)+' s'):''):'';
  if(!c||!c.available){el.innerHTML='<h2>Prefix cache</h2><div class="sub">'+esc((c&&c.error)||'server offline')+'</div>'+(hr?'<div style="height:6px"></div>'+hr:'');return}
  if(!(c.budget_mb>0)){
    el.innerHTML='<h2>Prefix cache</h2>'+
      (c.note?'<div class="sub" style="margin-bottom:6px">'+esc(c.note)+'</div>':'')+
      row('Mode','Live GPU prefix rewind')+
      (hr?'<div style="height:6px"></div>'+hr:'')+
      (p&&p.requests?row('Tokens reused (log)',fmt(p.reused_tokens)):'');
    return;
  }
  const u=c.util_pct!=null?c.util_pct:0;
  el.innerHTML='<h2>Prefix cache</h2>'+
    (c.note?'<div class="sub" style="margin-bottom:6px">'+esc(c.note)+'</div>':'')+
    row('Entries',fmt(c.entries)+(c.avg_entry_mb!=null?' · '+f1(c.avg_entry_mb)+' MB avg':''))+
    row('Resident',f1(c.used_mb)+' / '+f0(c.budget_mb)+' MB'+(c.util_pct!=null?' ('+f1(c.util_pct)+'%)':''))+
    '<div class="bar"><i style="width:'+Math.min(100,u)+'%;background:'+(u>90?'var(--bad)':BLUE)+'"></i></div>'+
    '<div style="height:6px"></div>'+hr+
    row('Engine hits',fmt(c.hits)+(c.avg_reused_per_hit!=null?' · '+fmt(c.avg_reused_per_hit)+' tok/hit':''))+
    row('Tokens reused',fmt(c.reused_tokens))+
    row('Entry TTL',esc(c.ttl_s)+' s');
}

function renderSsd(s){
  const el=$('#c-ssd');
  if(!s||!s.available){el.innerHTML='<h2>SSD block cache</h2><div class="sub">'+esc((s&&s.error)||'not configured')+'</div>';return}
  const u=s.fs_used_pct!=null?s.fs_used_pct:0;
  el.innerHTML='<h2>SSD block cache</h2>'+
    row('Snapshots',fmt(s.snapshots)+' · '+f1(s.snapshot_mb)+' MB')+
    row('512-tok blocks',fmt(s.blocks)+' · '+f1(s.block_mb)+' MB')+
    row('Block tokens',fmt(s.block_tokens))+
    row('On disk',f1(s.total_gb)+' GB')+
    (s.fs_total_gb!=null?row('Filesystem',f1(s.fs_free_gb)+' GB free / '+f0(s.fs_total_gb)+' GB')+
      '<div class="bar"><i style="width:'+Math.min(100,u)+'%;background:'+(u>90?'var(--bad)':PURPLE)+'"></i></div>':'')+
    '<div class="sub path" style="margin-top:6px">'+esc(s.dir)+(s.newest_t?' · last write '+esc(clock(s.newest_t)):'')+'</div>';
}

function renderServer(s){
  const pm=phaseMeta(s);
  const state='<span style="color:'+pm.color+';font-weight:600">'+(s.online&&s.loaded?'● ':'○ ')+esc(pm.label)+(pm.detail?' ('+esc(pm.detail)+')':'')+'</span>';
  let idleRow='';
  if(s.online){
    const busy=ACTIVE_PHASES.has(s.phase)||s.phase==='loading';
    if(!busy&&s.idle_s!=null&&s.idle_unload_s>0)idleRow=row('Idle / auto-unload',fmtDur(s.idle_s)+' / '+fmtDur(s.idle_unload_s));
    else if(!busy&&s.idle_s!=null)idleRow=row('Idle',fmtDur(s.idle_s));
    else if(s.idle_unload_s>0)idleRow=row('Auto-unload',fmtDur(s.idle_unload_s));
  }
  let btnHtml='';
  if(s.online){
    const st=vramBtnState(s,true);
    btnHtml='<div style="margin-top:10px"><button type="button" onclick="toggleModel()" class="'+st.cls+'"'+(st.disabled?' disabled':'')+(st.title?' title="'+esc(st.title)+'"':'')+'>'+esc(st.text)+'</button></div>';
  }
  $('#c-server').innerHTML='<h2>Server</h2>'+
    row('Activity',state)+
    row('Backend','<span class="tag">'+esc(s.backend.replace(/^https?:\/\//,''))+'</span>')+
    row('Model','<span class="tag">'+esc(s.model||'—')+'</span>')+
    (s.ctx?row('Context',fmt(s.ctx)+' tok'):'')+
    (s.last_load_s!=null?row('Last load',f1(s.last_load_s)+' s'):'')+
    idleRow+btnHtml;
}

// dual-axis time chart: tok/s (left, amber area) + reuse % (right, 0-100 blue line)
function renderSpeed(tl){
  const el=$('#ch-speed');
  const valid=(tl||[]).filter(p=>p&&p.t!=null&&Number.isFinite(p.t));
  if(valid.length<1){el.innerHTML=empty(700,230,'no requests logged yet');return}
  const W=700,H=230,P={l:46,r:46,t:14,b:26};
  const t0=valid[0].t,t1=valid[valid.length-1].t,span=t1-t0;
  const X=t=>span>0?P.l+(t-t0)/span*(W-P.l-P.r):P.l+(W-P.l-P.r)/2;
  const vs=valid.map(p=>p.tok_s).filter(v=>v!=null);
  let vMin=0,vMax=100;
  if(vs.length){vMin=Math.max(0,Math.floor((Math.min(...vs)-10)/50)*50);vMax=Math.ceil((Math.max(...vs)+10)/50)*50;if(vMax<=vMin)vMax=vMin+50;}
  const Y=v=>H-P.b-(v-vMin)/(vMax-vMin)*(H-P.t-P.b);
  const YR=v=>H-P.b-(v/100)*(H-P.t-P.b);
  let g='';
  for(let i=0;i<=4;i++){
    const v=vMin+(vMax-vMin)*i/4,yy=Y(v);
    g+='<line x1="'+P.l+'" y1="'+yy.toFixed(1)+'" x2="'+(W-P.r)+'" y2="'+yy.toFixed(1)+'" stroke="'+GRID+'" stroke-width="1"/>';
    g+='<text x="'+(P.l-6)+'" y="'+(yy+3).toFixed(1)+'" fill="'+AMBER+'" font-size="10" text-anchor="end">'+f0(v)+'</text>';
    g+=`<text x="${W-P.r+6}" y="${(yy+3).toFixed(1)}" fill="${BLUE}" font-size="10">${100*i/4}%</text>`;
  }
  if(span>0){
    for(let i=0;i<=4;i++){const t=t0+span*i/4;g+=`<text x="${X(t).toFixed(1)}" y="${H-8}" fill="${MUTE}" font-size="10" text-anchor="middle">${fmtAxisTime(t,span)}</text>`;}
  }else{
    g+=`<text x="${X(t0).toFixed(1)}" y="${H-8}" fill="${MUTE}" font-size="10" text-anchor="middle">${fmtAxisTime(t0,0)}</text>`;
  }
  // reuse line + points
  const rpts=valid;
  if(rpts.length>1&&span>0){
    g+='<path d="'+rpts.map((p,i)=>(i?'L':'M')+X(p.t).toFixed(1)+' '+YR((p.reuse||0)*100).toFixed(1)).join(' ')+'" fill="none" stroke="'+BLUE+'" stroke-width="1.6" opacity="0.9"/>';
  }
  for(const p of rpts){
    const tip=esc(clock(p.t)+' · reuse '+pctv(p.reuse)+(p.tok_s!=null?' · '+f1(p.tok_s)+' tok/s':''));
    const vis=rpts.length===1||span<=0;
    g+=`<circle cx="${X(p.t).toFixed(1)}" cy="${YR((p.reuse||0)*100).toFixed(1)}" r="${vis?3.5:4}" fill="${BLUE}" fill-opacity="${vis?1:0}"><title>${tip}</title></circle>`;
  }
  // tok/s area + line + points
  const pts=valid.filter(p=>p.tok_s!=null);
  if(pts.length>1&&span>0){
    const line=pts.map((p,i)=>(i?'L':'M')+X(p.t).toFixed(1)+' '+Y(p.tok_s).toFixed(1)).join(' ');
    g+='<path d="'+line+' L '+X(pts[pts.length-1].t).toFixed(1)+' '+Y(vMin).toFixed(1)+' L '+X(pts[0].t).toFixed(1)+' '+Y(vMin).toFixed(1)+' Z" fill="'+AMBER+'" opacity="0.13"/>';
    g+='<path d="'+line+'" fill="none" stroke="'+AMBER+'" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>';
  }
  for(const p of pts){
    const tip=esc(clock(p.t)+' · '+f1(p.tok_s)+' tok/s · reuse '+pctv(p.reuse)+(p.gen!=null?' · '+fmt(p.gen)+' gen':''));
    const vis=pts.length===1||span<=0;
    g+=`<circle cx="${X(p.t).toFixed(1)}" cy="${Y(p.tok_s).toFixed(1)}" r="${vis?4:4.5}" fill="${AMBER}" fill-opacity="${vis?1:0}"><title>${tip}</title></circle>`;
  }
  el.innerHTML='<svg viewBox="0 0 '+W+' '+H+'">'+g+'</svg>';
}

function renderHist(h){
  const el=$('#ch-hist');
  if(!h||!h.counts||!h.counts.length){el.innerHTML=empty(700,230,'no decode speed data yet');$('#hist-note').textContent='';return}
  const W=700,H=230,P={l:40,r:14,t:18,b:28};
  const n=h.counts.length,max=Math.max(...h.counts,1),bw=(W-P.l-P.r)/n;
  const barW=Math.max(2,Math.min(bw-4,60));
  let g='';
  for(let i=0;i<n;i++){
    const c=h.counts[i],bh=c/max*(H-P.t-P.b),cx=P.l+(i+0.5)*bw,x=cx-barW/2,y=H-P.b-bh;
    const lo=h.labels[i],hi=h.bw?Math.round(lo+h.bw):lo;
    const tip=n>1?`${lo}–${hi} ${h.unit}: ${c} req`:`${lo} ${h.unit}: ${c} req`;
    g+=`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0,bh).toFixed(1)}" rx="1" fill="${AMBER}" opacity="0.85"><title>${esc(tip)}</title></rect>`;
    if(c>0)g+=`<text x="${cx.toFixed(1)}" y="${(y-4).toFixed(1)}" fill="${MUTE}" font-size="10" text-anchor="middle">${c}</text>`;
    g+=`<text x="${cx.toFixed(1)}" y="${H-10}" fill="${MUTE}" font-size="10" text-anchor="middle">${h.labels[i]}</text>`;
  }
  g+=`<line x1="${P.l}" y1="${H-P.b}" x2="${W-P.r}" y2="${H-P.b}" stroke="${GRID}"/>`;
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}">${g}</svg>`;
  $('#hist-note').textContent=n===1?`1 bin (${h.labels[0]} ${h.unit})`:`${n} bins of ${h.bw||'?'} ${h.unit} (left edges)`;
}

function renderPhase(ph){
  const el=$('#ch-phase');
  const segs=[['think',ph.think,PURPLE],['content',ph.content,BLUE],['tool',ph.tool,ORANGE]].filter(s=>s[1]>0);
  const total=segs.reduce((a,s)=>a+s[1],0);
  if(!total){el.innerHTML=empty(300,180,'no output tokens yet');return}
  const cx=90,cy=90,R=78,r=50;
  let paths='';
  if(segs.length===1){
    const [name,val,col]=segs[0];
    paths=`<circle cx="${cx}" cy="${cy}" r="${(R+r)/2}" fill="none" stroke="${col}" stroke-width="${R-r}"><title>${esc(name+': '+fmt(val)+' tokens (100%)')}</title></circle>`;
  }else{
    let ang=-Math.PI/2;
    const pt=(rad,ang)=>[(cx+rad*Math.cos(ang)).toFixed(2),(cy+rad*Math.sin(ang)).toFixed(2)];
    for(const [name,val,col] of segs){
      const a2=ang+val/total*2*Math.PI,large=(a2-ang)>Math.PI?1:0;
      const [x0,y0]=pt(R,ang),[x1,y1]=pt(R,a2),[x2,y2]=pt(r,a2),[x3,y3]=pt(r,ang);
      const tip=esc(name+': '+fmt(val)+' tokens ('+Math.round(100*val/total)+'%)');
      paths+=`<path d="M${x0} ${y0} A${R} ${R} 0 ${large} 1 ${x1} ${y1} L${x2} ${y2} A${r} ${r} 0 ${large} 0 ${x3} ${y3} Z" fill="${col}"><title>${tip}</title></path>`;
      ang=a2;
    }
  }
  let legend='<div class="legend" style="flex-direction:column;gap:6px">';
  for(const [name,val,col] of segs){
    legend+=`<span><i class="sw" style="background:${col}"></i>${name} — ${fmt(val)} (${Math.round(100*val/total)}%)</span>`;
  }
  legend+='</div>';
  el.innerHTML=`<div style="display:flex;gap:20px;align-items:center;flex-wrap:wrap">
    <svg class="donut-svg" width="180" height="180" viewBox="0 0 180 180">${paths}
      <text x="90" y="86" fill="#d8dde4" font-size="19" font-weight="700" text-anchor="middle"><title>${esc(fmt(total)+' tokens')}</title>${fmtCompact(total)}</text>
      <text x="90" y="104" fill="${MUTE}" font-size="11" text-anchor="middle">tokens</text></svg>
    <div style="flex:1;min-width:160px">${legend}</div></div>`;
}

function renderMtp(a){
  const rate=a.accept_rate||0;
  $('#ch-mtp').innerHTML=
    '<div class="big">'+pctv(a.accept_rate)+' <small style="font-size:13px;color:var(--muted)">accepted</small></div>'+
    '<div class="bar"><i style="width:'+(rate*100)+'%;background:'+GREEN+'"></i></div>'+
    '<div style="height:8px"></div>'+
    row('Drafted tokens',fmt(a.total_drafted))+
    row('Accepted tokens',fmt(a.total_accepted))+
    row('Rejected',fmt(a.total_drafted-a.total_accepted))+
    row('Avg tokens / step',f1(a.avg_gen_per_step))+
    row('Tool calls',fmt(a.total_tool_calls));
}

function renderTable(rows){
  const t=$('#tbl');
  if(!rows||!rows.length){t.innerHTML='<tbody><tr><td style="color:var(--muted);text-align:center;padding:18px">no requests logged yet</td></tr></tbody>';return}
  let h='<thead><tr><th>time</th><th>prompt</th><th>reused</th><th>gen</th><th>tok/s</th><th>prefill</th><th>accept</th><th>tools</th><th>effort</th><th>stop</th></tr></thead><tbody>';
  for(const r of rows){
    const rp=r.prompt?Math.round(100*(r.reused||0)/r.prompt):null;
    const reusedCell=r.reused!=null?(fmt(r.reused)+(rp!=null?' <span class="sub">('+rp+'%)</span>':'')):'—';
    const prefillCell=r.prefill_ms!=null?f0(r.prefill_ms)+' ms':'—';
    const rCls=['stop','length','tool_calls','error'].includes(r.reason)?' '+r.reason:'';
    h+='<tr><td>'+esc(clock(r.t))+'</td><td>'+fmt(r.prompt)+'</td><td>'+reusedCell+'</td><td>'+fmt(r.n_gen)+'</td>'+
       `<td><b>${f1(r.tok_s)}</b></td><td>${prefillCell}</td><td>${pctv(r.accept)}</td>`+
       `<td>${fmt(r.tool_calls||0)}</td><td><span class="tag">${esc(r.effort||'—')}</span></td>`+
       `<td><span class="tag${rCls}">${esc(r.reason||'—')}</span></td></tr>`;
  }
  t.innerHTML=h+'</tbody>';
}

$('#sel-win').value=_win;$('#sel-pf').value=_pfMode;
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!_paused)load();});
load();setInterval(()=>{if(!_paused&&!document.hidden)load();},2000);
</script></body></html>"""


# --------------------------------------------------------------------------- http
class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        sp = urllib.parse.urlsplit(self.path)
        raw_path = urllib.parse.unquote(sp.path)
        try:
            if raw_path.startswith("/v1/"):
                v1_path, query = chat_ui.normalize_v1_path(self.path)
                if v1_path is None:
                    return self._json(404, {"error": "not found"})
                return chat_ui.proxy_v1(self, BE, "GET", v1_path, query)
            path = raw_path.rstrip("/")
            if path == "/api/scoria/ui":
                return self._json(200, {"service": "scoria-ui", "backend": BE, "host": A.host})
            if path in ("", "/index.html", "/chat"):
                b = chat_ui.HTML.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif path == "/dashboard":
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif path == "/favicon.svg":
                b = chat_ui.logo_svg()
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif path == "/api/stats":
                qs = urllib.parse.parse_qs(sp.query)
                win = (qs.get("window") or ["all"])[0]
                if win not in ("all", "50", "200", "24h", "restart"):
                    win = "all"
                srv = server_info()
                active_log, all_recs = resolve_log_records(srv)
                recs = filter_records(all_recs, win, started=srv.get("started"))
                agg, hist, timeline, recent = aggregate(recs)
                self._json(200, {"now": time.time(), "log": active_log, "window": win, "total_logged": len(all_recs),
                                 "server": srv, "cache": cache_stats(srv), "ssd": ssd_stats(srv),
                                 "prefix": prefix_metrics(recs), "gpu": gpu_stats(),
                                 "agg": agg, "hist": hist, "timeline": timeline, "recent": recent})
            else:
                self._json(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        sp = urllib.parse.urlsplit(self.path)
        raw_path = urllib.parse.unquote(sp.path)
        try:
            if raw_path.startswith("/v1/"):
                v1_path, query = chat_ui.normalize_v1_path(self.path)
                if v1_path is None:
                    return self._json(404, {"error": "not found"})
                return chat_ui.proxy_v1(self, BE, "POST", v1_path, query)
            path = raw_path.rstrip("/")
            if path in ("/api/unload", "/api/load"):
                ep = "/unload" if path == "/api/unload" else "/load"
                try:
                    res = _post_json(BE + ep, timeout=120)
                except Exception as e:
                    return self._json(502, {"error": _clean_backend_error(e)})
                with _srv_lock:
                    _srv_cache["t"] = 0.0
                with _gpu_lock:
                    _gpu_cache["t"] = 0.0
                if path == "/api/unload":
                    with _cache_lock:
                        _cache_last["data"] = None
                self._json(200, res)
            else:
                self._json(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass


def configure(argv=None):
    """Parse CLI args and rebind the module-level config (A, BE, LOG) the handlers read."""
    global A, BE, LOG
    A = build_parser().parse_args(argv)
    BE = A.backend.rstrip("/")
    LOG = LogStore(A.log)
    return A


if __name__ == "__main__":
    configure()
    print("scoria dashboard on http://%s:%d/  (backend %s, log %s)" % (A.host, A.port, BE, A.log), flush=True)
    DashboardServer((A.host, A.port), H).serve_forever()
