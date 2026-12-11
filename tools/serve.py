#!/usr/bin/env python3
"""OpenAI-compatible chat server for scoria (one request at a time).

Front end only: Qwen's own chat encoder / response parser (the checkpoint's encoding_qwen4.py, via its tokenizer)
renders the prompt and parses tool calls; build/scoria-serve runs the model (prefix reuse, sampling, drafting).
Streams reasoning as `reasoning_content`, text as `content`, tool calls at the end. Every request is logged to a JSONL
file with its prompt reuse, prefill time and decode speed.

usage: serve.py PACK [--port 8080] [--ctx 65536] [--model-dir DIR] [--log FILE] [--effort high]
"""
import argparse, base64, hashlib, io, json, os, signal, struct, subprocess, sys, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--profile", default=None, choices=["q5-stream", "q5k-max"],
                help="VRAM/quality preset: q5-stream (5.25 bpw q5g64 + FP16 KV stream, 8192-group cache) "
                     "or q5k-max (5.5 bpw Q5_K + INT8 KV stream, 4096-group cache)")
ap.add_argument("--ctx", type=int, default=None, help="max context length (default 65536, or 262144 with --profile)")
ap.add_argument("--kv", type=int, default=0)
ap.add_argument("--kv-stream", action="store_true", help="enable Host-RAM QSA KV streaming")
ap.add_argument("--kv-cache-g", type=int, default=0, help="GPU hot-group cache per QSA layer (power of 2 >= 512)")
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data
ap.add_argument("--model-dir", default=os.path.join(WS, "Qwen4-35B-A3B"))
ap.add_argument("--model-id", default="scoria-qwen4-35b-a3b")
ap.add_argument("--log", default=os.path.join(WS, "refout", "serve-log.jsonl"))
ap.add_argument("--effort", default="high", help="reasoning effort when the request names none: xhigh|high|low|off")
ap.add_argument("--engine-bin", default=os.path.join(ROOT, "build", "scoria-serve"), help="path to scoria-serve binary")
ap.add_argument("--engine-args", default="", help="extra args for scoria-serve")
ap.add_argument("--cache-mb", type=int, default=4096, help="prefix cache budget in MiB (0 disables)")
ap.add_argument("--cache-ttl", type=int, default=1800, help="prefix cache entry TTL in seconds (0 disables expiry)")
ap.add_argument("--cache-dir", default="", help="persist prefix cache snapshots to this SSD directory (empty = host RAM)")
ap.add_argument("--idle-unload", type=int, default=0,
                help="unload scoria-serve (freeing all VRAM) after N idle seconds; auto-reloads on next request (0 disables)")
ap.add_argument("--lazy-load", action="store_true",
                help="start HTTP server immediately without loading weights until the first request or POST /load")
ap.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True,
                help="enable vision encoder (default: on, CPU offload; use --vision-device cuda for opt-in 5060M)")
ap.add_argument("--vision-device", default="cpu", choices=["cpu", "cuda"],
                help="vision encoder device: cpu (default, XTX-only systems) or cuda (opt-in RTX 5060M)")
ap.add_argument("--vision-mode", default="bf16", choices=["bf16", "fp8", "nvfp4"],
                help="CUDA vision encoder precision (when --vision-device cuda)")
ap.add_argument("--vision-lib", default="",
                help="path to libscoria_vision.so (default: next to --engine-bin)")
ap.add_argument("--vision-swap", type=int, default=0,
                help="Path B dynamic swap: suspend K prefill layers on 5060M and load vision on-demand (0 = resident Path A)")
A = ap.parse_args()
if A.ctx is None:
    A.ctx = 262144 if A.profile else 65536

from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained(A.model_dir, trust_remote_code=True)
sys.path.insert(0, A.model_dir)
import encoding_qwen4 as Q  # noqa: E402

GEN = json.load(open(os.path.join(A.model_dir, "generation_config.json")))
IM_END, EOT = 248046, 248044
THINK_O = TOK.tokenize_segment(Q.THINK_O, allow_special=True)[0]
THINK_C = TOK.tokenize_segment(Q.THINK_C, allow_special=True)[0]
TOOL_O = TOK.tokenize_segment(Q.TOOL_CALL_O, allow_special=True)[0]
STOPS = [IM_END, EOT]


class Engine:
    def __init__(self):
        cmd = [A.engine_bin, A.pack]
        if A.profile:
            cmd += ["--profile", A.profile]
        if A.ctx is not None:
            cmd += ["--ctx", str(A.ctx)]
        if A.kv:
            cmd += ["--kv", str(A.kv)]
        if A.kv_stream:
            cmd += ["--kv-stream"]
        if A.kv_cache_g:
            cmd += ["--kv-cache-g", str(A.kv_cache_g)]
        extra = A.engine_args.split()
        if "--cache-mb" not in extra:
            cmd += ["--cache-mb", str(A.cache_mb)]
        if "--cache-ttl" not in extra:
            cmd += ["--cache-ttl", str(A.cache_ttl)]
        if A.cache_dir and "--cache-dir" not in extra:
            cmd += ["--cache-dir", A.cache_dir]
        cmd += extra
        self.cmd = cmd
        self.p = None
        self.ctx = A.ctx
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self.last_load_s = None
        self.phase = "unloaded"
        self.phase_since = time.monotonic()
        self.phase_detail = {}
        if not A.lazy_load:
            with self.lock:
                self._start_locked()
        if A.idle_unload > 0:
            t = threading.Thread(target=self._watchdog, daemon=True)
            t.start()

    def set_phase(self, phase, detail=None):
        self.phase = phase
        self.phase_since = time.monotonic()
        self.phase_detail = detail or {}

    def is_loaded(self):
        return self.p is not None and self.p.poll() is None

    def _start_locked(self):
        if self.is_loaded():
            return 0.0
        self.set_phase("loading")
        t0 = time.monotonic()
        p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = p.stdout.readline()
        if not line.startswith("READY"):
            self.set_phase("unloaded")
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                pass
            raise RuntimeError("engine failed to start: " + line)
        parts = line.split()
        if len(parts) >= 2:
            self.ctx = int(parts[1])
        self.p = p
        self.last_used = time.monotonic()
        self.last_load_s = round(self.last_used - t0, 2)
        self.set_phase("idle")
        print(f"scoria-serve loaded in {self.last_load_s:.2f} s (ctx {self.ctx})", file=sys.stderr, flush=True)
        return self.last_load_s

    def _stop_locked(self, reason="manual"):
        if not self.is_loaded():
            self.p = None
            self.set_phase("unloaded")
            return False
        p = self.p
        self.p = None
        try:
            p.stdin.write("Q\n")
            p.stdin.flush()
            p.wait(timeout=10)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        self.set_phase("unloaded")
        print(f"scoria-serve unloaded ({reason}), VRAM freed", file=sys.stderr, flush=True)
        return True

    def ensure_loaded(self):
        with self.lock:
            return self._start_locked()

    def unload(self, reason="manual"):
        with self.lock:
            return self._stop_locked(reason)

    def status(self):
        loaded = self.is_loaded()
        now = time.monotonic()
        phase = self.phase
        if not loaded and phase not in ("loading", "unloaded"):
            phase = "unloaded"
        return {
            "status": "ok",
            "loaded": loaded,
            "phase": phase,
            "phase_s": round(now - self.phase_since, 1),
            "phase_detail": dict(self.phase_detail),
            "ctx": self.ctx,
            "idle_s": round(now - self.last_used, 1) if loaded else None,
            "idle_unload_s": A.idle_unload,
            "last_load_s": self.last_load_s,
        }

    def _watchdog(self):
        while True:
            time.sleep(5)
            if not self.is_loaded():
                continue
            if time.monotonic() - self.last_used < A.idle_unload:
                continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if self.is_loaded() and (time.monotonic() - self.last_used >= A.idle_unload):
                    self._stop_locked(f"idle {A.idle_unload}s")
            finally:
                self.lock.release()

    def cache_stats(self):
        with self.lock:
            if not self.is_loaded():
                return {"loaded": False, "entries": 0, "used_mb": 0.0, "budget_mb": float(A.cache_mb),
                        "ttl_s": A.cache_ttl, "hits": 0, "reused_tokens": 0}
            self.p.stdin.write("S\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line or not line.startswith("S "):
                return {"loaded": False, "error": line.strip() if line else "engine exited"}
            f = line.split()
            return {"loaded": True, "entries": int(f[1]), "used_mb": float(f[2]), "budget_mb": float(f[3]),
                    "ttl_s": int(f[4]), "hits": int(f[5]), "reused_tokens": int(f[6])}

    def suspend_5060m(self, k: int):
        self._start_locked()
        self.p.stdin.write(f"VS {k}\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line or not line.startswith("OK"):
            raise RuntimeError("VS failed: " + (line or "eof"))

    def resume_5060m(self):
        self.p.stdin.write("VR\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line or not line.startswith("OK"):
            raise RuntimeError("VR failed: " + (line or "eof"))

    def generate(self, prompt, max_new, temp, top_p, top_k, seed, prefix_hints=(), vision_arg=None):
        """yields ('R', dict) once, then ('T', [ids]) ..., then ('D', dict). Caller holds self.lock."""
        self._start_locked()
        self.last_used = time.monotonic()
        self.set_phase("prefilling", {"prompt": len(prompt)})
        if prefix_hints:
            self.p.stdin.write("P " + str(len(prefix_hints)) + " " + " ".join(str(x) for x in prefix_hints) + "\n")
        if vision_arg is not None:
            shm_path, rope_delta = vision_arg
            self.p.stdin.write(f"V {shm_path} {rope_delta}\n")
        req = [max_new, temp, top_p, top_k, seed, len(STOPS), *STOPS, len(prompt), *prompt]
        self.p.stdin.write("G " + " ".join(str(x) for x in req) + "\n")
        self.p.stdin.flush()
        try:
            gen_count = 0
            while True:
                line = self.p.stdout.readline()
                if not line:
                    self.p = None
                    raise RuntimeError("engine exited")
                f = line.split()
                if f[0] == "T":
                    toks = [int(x) for x in f[1:]]
                    gen_count += len(toks)
                    self.phase_detail["gen"] = gen_count
                    yield "T", toks
                elif f[0] == "R":
                    info = {"reused": int(f[1]), "prefilled": int(f[2]), "prefill_ms": float(f[3])}
                    self.set_phase("decoding", {"prompt": len(prompt), "reused": info["reused"],
                                                "prefilled": info["prefilled"], "gen": 0})
                    yield "R", info
                elif f[0] == "D":
                    d = {"reason": f[1], "n_gen": int(f[2]), "decode_ms": float(f[3]), "steps": int(f[4])}
                    if len(f) > 6:
                        d["drafted"], d["accepted"] = int(f[5]), int(f[6])
                    yield "D", d
                    return
                elif f[0] == "E":
                    raise RuntimeError("engine: " + line[2:].strip())
        finally:
            self.last_used = time.monotonic()
            self.set_phase("idle" if self.is_loaded() else "unloaded")


ENGINE = Engine()
VISION = None
VISION_LIB = ""
VISION_SWAP = A.vision_swap if A.vision_device == "cuda" else 0
if A.vision:
    sys.path.insert(0, HERE)
    from vision_5060m import VisionEncoder5060M, VisionEncoderCPU, compute_mrope_3d
    if A.vision_device == "cuda":
        vlib = A.vision_lib or os.path.join(os.path.dirname(os.path.abspath(A.engine_bin)), "libscoria_vision.so")
        if os.path.exists(vlib):
            VISION_LIB = vlib
            if VISION_SWAP <= 0:
                try:
                    VISION = VisionEncoder5060M(A.model_dir, vlib, mode=A.vision_mode)
                except Exception as e:
                    print(f"5060M vision encoder unavailable ({e}); falling back to CPU vision", file=sys.stderr, flush=True)
                    VISION = VisionEncoderCPU(A.model_dir)
            else:
                print(f"5060M vision dynamic-swap enabled (suspend {VISION_SWAP} layers on image)", flush=True)
        else:
            print(f"{vlib} not found; falling back to CPU vision encoder", file=sys.stderr, flush=True)
            VISION = VisionEncoderCPU(A.model_dir)
    else:
        VISION = VisionEncoderCPU(A.model_dir)
        print("CPU vision encoder enabled (lazy-loads on first image; pass --vision-device cuda for 5060M)", flush=True)


def load_pil_image(url: str):
    from PIL import Image
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64)))
    with urllib.request.urlopen(url, timeout=15) as r:
        return Image.open(io.BytesIO(r.read()))


_VIS_EMB_CACHE = {}  # sha256(url) -> (np.ndarray [n_tok, 2048], (t, gh, gw))
_VIS_CPU_FALLBACK = None


def encode_images_cached(urls):
    global _VIS_CPU_FALLBACK
    import numpy as np
    out_emb, out_grids, miss_idx, miss_imgs = [None] * len(urls), [None] * len(urls), [], []
    keys = [hashlib.sha256(u.encode("utf-8", "ignore")).hexdigest() for u in urls]
    for i, (u, k) in enumerate(zip(urls, keys)):
        hit = _VIS_EMB_CACHE.get(k)
        if hit is not None:
            out_emb[i], out_grids[i] = hit
        else:
            miss_idx.append(i)
            miss_imgs.append(load_pil_image(u))
    if miss_imgs:
        # Encode one image at a time (ViT attention is strictly per-image via cu_seqlens) so multi-image
        # conversations never blow past 5060M scratch VRAM; fall back to CPU encoder if CUDA OOMs.
        def _encode_one(enc, img):
            try:
                e, g = enc.encode_images([img])
                enc.trim_scratch()
                return e, g[0]
            except Exception as ex:
                if "out of memory" in str(ex).lower() or "scoria_vision_forward" in str(ex):
                    enc.trim_scratch()
                    print(f"5060M vision OOM ({ex}); falling back to CPU vision for this image", file=sys.stderr, flush=True)
                    global _VIS_CPU_FALLBACK
                    if _VIS_CPU_FALLBACK is None:
                        _VIS_CPU_FALLBACK = VisionEncoderCPU(A.model_dir)
                    e, g = _VIS_CPU_FALLBACK.encode_images([img])
                    return e, g[0]
                raise

        if VISION is not None:
            for idx, img in zip(miss_idx, miss_imgs):
                sl, grid = _encode_one(VISION, img)
                out_emb[idx], out_grids[idx] = sl.copy(), grid
                if len(_VIS_EMB_CACHE) >= 64:
                    _VIS_EMB_CACHE.pop(next(iter(_VIS_EMB_CACHE)))
                _VIS_EMB_CACHE[keys[idx]] = (out_emb[idx], grid)
        else:
            with ENGINE.lock:
                ENGINE.suspend_5060m(VISION_SWAP)
                enc = VisionEncoder5060M(A.model_dir, VISION_LIB, mode=A.vision_mode)
                try:
                    for idx, img in zip(miss_idx, miss_imgs):
                        sl, grid = _encode_one(enc, img)
                        out_emb[idx], out_grids[idx] = sl.copy(), grid
                        if len(_VIS_EMB_CACHE) >= 64:
                            _VIS_EMB_CACHE.pop(next(iter(_VIS_EMB_CACHE)))
                        _VIS_EMB_CACHE[keys[idx]] = (out_emb[idx], grid)
                finally:
                    enc.close()
                ENGINE.resume_5060m()
    return np.concatenate(out_emb, axis=0), out_grids


def extract_content_and_images(content, images_out):
    if content is None or isinstance(content, str):
        return content
    has_img = any(isinstance(c, dict) and c.get("type") in ("image_url", "input_image", "image") for c in content)
    if not has_img:
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") in ("text", "input_text"):
                parts.append(c.get("text", ""))
        return "".join(parts)
    out_parts = []
    for c in content:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t in ("text", "input_text"):
            out_parts.append({"type": "text", "text": c.get("text", "")})
        elif t in ("image_url", "input_image"):
            u = c.get("image_url")
            if isinstance(u, dict):
                u = u.get("url", "")
            if u and (VISION is not None or (VISION_SWAP > 0 and VISION_LIB)):
                images_out.append(u)
                out_parts.append({"type": "image"})
    return out_parts


def norm_messages(msgs):
    out, images = [], []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if "content" in m:
            m["content"] = extract_content_and_images(m["content"], images)
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out, images


def effort_of(body):
    e = body.get("reasoning_effort")
    if isinstance(body.get("reasoning"), dict):
        e = body["reasoning"].get("effort", e)
    if e is None:
        return A.effort
    return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh",
            "none": "off", "off": "off"}.get(e, A.effort)


class Stream:
    """Splits generated ids into reasoning / content / tool-call phases and yields text deltas."""

    def __init__(self, thinking):
        self.phase = "think" if thinking else "content"
        self.buf, self.sent = [], ""
        self.counts = {"think": 0, "content": 0, "tool": 0}

    def _flush(self):
        s = TOK.decode(self.buf)
        if s.endswith("�"):
            return None
        d, self.sent = s[len(self.sent):], s
        return d or None

    def feed(self, ids):
        out = []
        for t in ids:
            if t in STOPS:
                continue
            if self.phase == "think" and t == THINK_C:
                self.phase, self.buf, self.sent = "content", [], ""
                self.counts["think"] += 1
                continue
            if self.phase != "tool" and t == TOOL_O:
                self.phase = "tool"
            self.counts[self.phase] += 1
            if self.phase == "tool":
                continue
            self.buf.append(t)
            d = self._flush()
            if d:
                out.append(("reasoning_content" if self.phase == "think" else "content", d))
        return out


def log(rec):
    with open(A.log, "a") as f:
        f.write(json.dumps(rec) + "\n")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            has_vis = bool(VISION is not None or (VISION_SWAP > 0 and VISION_LIB))
            return self._json(200, {"object": "list", "data": [{
                "id": A.model_id, "object": "model", "owned_by": "scoria",
                "capabilities": {"vision": has_vis, "reasoning": True, "tools": True},
            }]})
        if self.path.startswith("/health"):
            return self._json(200, ENGINE.status())
        if self.path.rstrip("/") == "/cache":
            return self._json(200, ENGINE.cache_stats())
        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.rstrip("/")
        if path == "/unload":
            unloaded = ENGINE.unload("http")
            return self._json(200, {"unloaded": unloaded, **ENGINE.status()})
        if path == "/load":
            try:
                load_s = ENGINE.ensure_loaded()
                return self._json(200, {"load_s": load_s, **ENGINE.status()})
            except Exception as e:
                return self._json(500, {"error": {"message": str(e)}})
        if not path.endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            msgs, images = norm_messages(body.get("messages", []))
            tools = body.get("tools") or []
            effort = effort_of(body)
            prompt = TOK.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True,
                                             return_dict=True, reasoning_effort=effort, preserve_thinking=True)["input_ids"]
            if prompt and isinstance(prompt[0], list):
                prompt = prompt[0]
            vision_arg = None
            vision_ms = 0.0
            if images and (VISION is not None or (VISION_SWAP > 0 and VISION_LIB)):
                ENGINE.set_phase("vision", {"images": len(images)})
                tv0 = time.time()
                try:
                    embeds, grids = encode_images_cached(images)
                finally:
                    if ENGINE.phase == "vision":
                        ENGINE.set_phase("idle" if ENGINE.is_loaded() else "unloaded")
                vision_ms = (time.time() - tv0) * 1000.0
                # Expand each 248056 placeholder to (t * gh * gw) // 4 tokens
                expanded = []
                gi = 0
                for tid in prompt:
                    if tid == 248056 and gi < len(grids):
                        t, gh, gw = grids[gi]
                        expanded.extend([248056] * ((t * gh * gw) // 4))
                        gi += 1
                    else:
                        expanded.append(tid)
                prompt = expanded
                pos3, rope_delta = compute_mrope_3d(prompt, grids)
                shm_path = f"/dev/shm/scoria_vis_{os.getpid()}_{uuid.uuid4().hex[:12]}.bin"
                with open(shm_path, "wb") as f:
                    f.write(struct.pack("<ii", embeds.shape[0], len(prompt)))
                    f.write(embeds.tobytes())
                    f.write(pos3.tobytes())
                vision_arg = (shm_path, rope_delta)
            prefix_hints = []
            sys_msgs = []
            for m in msgs:
                if m.get("role") == "system":
                    sys_msgs.append(m)
                else:
                    break
            if (sys_msgs or tools) and len(sys_msgs) < len(msgs):
                try:
                    sys_ids = TOK.apply_chat_template(sys_msgs, tools=tools, add_generation_prompt=False, tokenize=True,
                                                      return_dict=True, reasoning_effort=effort, preserve_thinking=True)["input_ids"]
                    if sys_ids and isinstance(sys_ids[0], list):
                        sys_ids = sys_ids[0]
                    k = 0
                    lim = min(len(sys_ids), len(prompt) - 1)
                    while k < lim and sys_ids[k] == prompt[k]:
                        k += 1
                    if k >= 128:
                        prefix_hints.append(k)
                except Exception:
                    pass
        except Exception as e:
            return self._json(400, {"error": {"message": f"render failed: {e}"}})
        thinking = bool(prompt) and prompt[-1] == THINK_O
        max_new = body.get("max_completion_tokens") or body.get("max_tokens") or 32768
        max_new = max(1, min(int(max_new), ENGINE.ctx - len(prompt) - 1))
        temp = body.get("temperature", GEN.get("temperature", 1.0))
        temp = 0.0 if temp is None else float(temp)
        top_p = float(body.get("top_p", GEN.get("top_p", 1.0)) or 1.0)
        top_k = int(body.get("top_k", GEN.get("top_k", 0)) or 0)
        seed = int(body.get("seed", time.time_ns() & 0xffffffff))
        stream = bool(body.get("stream"))
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        with ENGINE.lock:
            self._run(prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints, vision_arg, vision_ms)

    def _chunk(self, rid, created, delta, finish=None, usage=None):
        obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": A.model_id,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage is not None:
            obj["usage"] = usage
        b = ("data: " + json.dumps(obj) + "\n\n").encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        self.wfile.flush()

    def _run(self, prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints=(), vision_arg=None, vision_ms=0.0):
        st = Stream(thinking)
        gen, info, done = [], {}, {}
        t0 = time.time()
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(rid, created, {"role": "assistant", "content": ""})
        text = {"reasoning_content": "", "content": ""}
        try:
            for kind, val in ENGINE.generate(prompt, max_new, temp, top_p, top_k, seed, prefix_hints, vision_arg):
                if kind == "R":
                    info = val
                elif kind == "T":
                    gen += val
                    for field, d in st.feed(val):
                        text[field] += d
                        if stream:
                            self._chunk(rid, created, {field: d})
                else:
                    done = val
        except Exception as e:
            if stream:
                self._chunk(rid, created, {"content": f"\n[scoria error: {e}]"}, finish="stop")
                self.wfile.write(b"0\r\n\r\n")
                return
            return self._json(500, {"error": {"message": str(e)}})
        body_ids = ([THINK_O] if thinking else []) + gen
        tool_calls = []
        try:
            parsed = Q.parse_assistant_response_ids(body_ids, TOK)
            for i, tc in enumerate(parsed.get("tool_calls") or []):
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                tool_calls.append({"index": i, "id": "call_" + uuid.uuid4().hex[:16], "type": "function",
                                   "function": {"name": fn.get("name"),
                                                "arguments": args if isinstance(args, str) else json.dumps(args)}})
        except Exception as e:
            print("parse:", e, file=sys.stderr)
        finish = "tool_calls" if tool_calls else ("stop" if done.get("reason") == "stop" else "length")
        n_gen = len(gen)
        usage = {"prompt_tokens": len(prompt), "completion_tokens": n_gen, "total_tokens": len(prompt) + n_gen,
                 "prompt_tokens_details": {"cached_tokens": info.get("reused", 0)}}
        dec_s = max(done.get("decode_ms", 0), 1e-3) / 1000
        timings = {"prompt_n": info.get("prefilled", 0), "prompt_ms": info.get("prefill_ms", 0),
                   "vision_ms": round(vision_ms, 1),
                   "predicted_n": n_gen, "predicted_ms": done.get("decode_ms", 0),
                   "predicted_per_second": n_gen / dec_s, "steps": done.get("steps", 0)}
        log({"t": time.time(), "prompt": len(prompt), **info, **done, "tok_s": round(n_gen / dec_s, 1),
             "phases": st.counts, "tool_calls": len(tool_calls), "temp": temp, "top_p": top_p, "top_k": top_k,
             "effort": "think" if thinking else "off", "wall_s": round(time.time() - t0, 2),
             **({"text": text, "ids": list(prompt), "gen": list(gen)} if os.environ.get("SCORIA_LOG_TEXT") else {})})
        if stream:
            if tool_calls:
                self._chunk(rid, created, {"tool_calls": tool_calls})
            self._chunk(rid, created, {}, finish=finish, usage=usage)
            if (body.get("stream_options") or {}).get("include_usage"):
                pass  # usage already rides the final chunk
            b = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            msg = {"role": "assistant", "content": text["content"] or None}
            if text["reasoning_content"]:
                msg["reasoning_content"] = text["reasoning_content"]
            if tool_calls:
                msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": A.model_id,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": usage, "timings": timings})


if __name__ == "__main__":
    srv = ThreadingHTTPServer((A.host, A.port), H)
    def _shutdown(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"scoria serve on http://{A.host}:{A.port}/v1 ({A.model_id}, idle_unload={A.idle_unload}s)", flush=True)
    try:
        srv.serve_forever()
    finally:
        ENGINE.unload("shutdown")
