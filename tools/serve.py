#!/usr/bin/env python3
"""OpenAI-compatible chat server for scoria (one request at a time).

Front end only: Qwen's own chat encoder / response parser (the checkpoint's encoding_qwen4.py, via its tokenizer)
renders the prompt and parses tool calls; build/scoria-serve runs the model (prefix reuse, sampling, drafting).
Streams reasoning as `reasoning_content`, text as `content`, tool calls at the end. Every request is logged to a JSONL
file with its prompt reuse, prefill time and decode speed.

usage: serve.py PACK [--port 8080] [--ctx 65536] [--model-dir DIR] [--log FILE] [--effort high]
"""
import argparse, json, os, queue, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--ctx", type=int, default=65536)
ap.add_argument("--kv", type=int, default=0)
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data
ap.add_argument("--model-dir", default=os.path.join(WS, "Qwen4-35B-A3B"))
ap.add_argument("--model-id", default="scoria-qwen4-35b-a3b")
ap.add_argument("--log", default=os.path.join(WS, "refout", "serve-log.jsonl"))
ap.add_argument("--effort", default="high", help="reasoning effort when the request names none: xhigh|high|low|off")
ap.add_argument("--engine-bin", default=os.path.join(ROOT, "build", "scoria-serve"), help="path to scoria-serve binary")
ap.add_argument("--engine-args", default="", help="extra args for scoria-serve")
ap.add_argument("--cache-mb", type=int, default=4096, help="host-RAM prefix cache budget in MiB (0 disables)")
ap.add_argument("--cache-ttl", type=int, default=1800, help="prefix cache entry TTL in seconds (0 disables expiry)")
ap.add_argument("--slots", type=int, default=1, help="concurrent decode slots (>1 enables continuous batching)")
A = ap.parse_args()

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
        cmd = [A.engine_bin, A.pack, "--ctx", str(A.ctx)]
        if A.kv:
            cmd += ["--kv", str(A.kv)]
        extra = A.engine_args.split()
        if "--cache-mb" not in extra:
            cmd += ["--cache-mb", str(A.cache_mb)]
        if "--cache-ttl" not in extra:
            cmd += ["--cache-ttl", str(A.cache_ttl)]
        if A.slots > 1 and "--slots" not in extra:
            cmd += ["--slots", str(A.slots)]
        cmd += extra
        self.concurrent = A.slots > 1
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError("engine failed to start: " + line)
        self.lock = threading.Lock()
        if self.concurrent:
            self._queues = {}
            self._stats_q = queue.Queue()
            self._dead = False
            threading.Thread(target=self._reader_loop, daemon=True).start()

    def _reader_loop(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                with self.lock:
                    self._dead = True
                    qs = list(self._queues.values())
                for q in qs:
                    q.put(("E", "engine exited"))
                self._stats_q.put("")
                return
            f = line.split()
            if not f:
                continue
            cmd = f[0]
            if cmd == "S":
                self._stats_q.put(line)
                continue
            if cmd in ("NR", "NT", "ND", "NE") and len(f) >= 2:
                with self.lock:
                    q = self._queues.get(f[1])
                if q is None:
                    continue
                if cmd == "NT":
                    q.put(("T", [int(x) for x in f[2:]]))
                elif cmd == "NR":
                    q.put(("R", {"reused": int(f[2]), "prefilled": int(f[3]), "prefill_ms": float(f[4])}))
                elif cmd == "ND":
                    d = {"reason": f[2], "n_gen": int(f[3]), "decode_ms": float(f[4]), "steps": int(f[5])}
                    if len(f) > 7:
                        d["drafted"], d["accepted"] = int(f[6]), int(f[7])
                    q.put(("D", d))
                elif cmd == "NE":
                    q.put(("E", " ".join(f[2:])))

    def cache_stats(self):
        if self.concurrent:
            with self.lock:
                if self._dead:
                    return {"error": "engine exited"}
                self.p.stdin.write("S\n")
                self.p.stdin.flush()
            line = self._stats_q.get()
            if not line or not line.startswith("S "):
                return {"error": line.strip() if line else "engine exited"}
            f = line.split()
            return {"entries": int(f[1]), "used_mb": float(f[2]), "budget_mb": float(f[3]),
                    "ttl_s": int(f[4]), "hits": int(f[5]), "reused_tokens": int(f[6])}
        with self.lock:
            self.p.stdin.write("S\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line or not line.startswith("S "):
                return {"error": line.strip() if line else "engine exited"}
            f = line.split()
            return {"entries": int(f[1]), "used_mb": float(f[2]), "budget_mb": float(f[3]),
                    "ttl_s": int(f[4]), "hits": int(f[5]), "reused_tokens": int(f[6])}

    def generate(self, prompt, max_new, temp, top_p, top_k, seed, prefix_hints=(), req_id=None):
        """yields ('R', dict) once, then ('T', [ids]) ..., then ('D', dict)"""
        if self.concurrent:
            rid = req_id or uuid.uuid4().hex[:16]
            q = queue.Queue()
            with self.lock:
                if self._dead:
                    raise RuntimeError("engine exited")
                self._queues[rid] = q
                if prefix_hints:
                    self.p.stdin.write("P " + str(len(prefix_hints)) + " " + " ".join(str(x) for x in prefix_hints) + "\n")
                req = [rid, max_new, temp, top_p, top_k, seed, len(STOPS), *STOPS, len(prompt), *prompt]
                self.p.stdin.write("N " + " ".join(str(x) for x in req) + "\n")
                self.p.stdin.flush()
            try:
                while True:
                    kind, val = q.get()
                    if kind == "E":
                        raise RuntimeError("engine: " + val)
                    yield kind, val
                    if kind == "D":
                        return
            finally:
                with self.lock:
                    self._queues.pop(rid, None)
        if prefix_hints:
            self.p.stdin.write("P " + str(len(prefix_hints)) + " " + " ".join(str(x) for x in prefix_hints) + "\n")
        req = [max_new, temp, top_p, top_k, seed, len(STOPS), *STOPS, len(prompt), *prompt]
        self.p.stdin.write("G " + " ".join(str(x) for x in req) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            f = line.split()
            if f[0] == "T":
                yield "T", [int(x) for x in f[1:]]
            elif f[0] == "R":
                yield "R", {"reused": int(f[1]), "prefilled": int(f[2]), "prefill_ms": float(f[3])}
            elif f[0] == "D":
                d = {"reason": f[1], "n_gen": int(f[2]), "decode_ms": float(f[3]), "steps": int(f[4])}
                if len(f) > 6:
                    d["drafted"], d["accepted"] = int(f[5]), int(f[6])
                yield "D", d
                return
            elif f[0] == "E":
                raise RuntimeError("engine: " + line[2:].strip())


ENGINE = Engine()


def text_of(content):
    if content is None:
        return None
    if isinstance(content, str):
        return content
    parts = []
    for c in content:
        if isinstance(c, dict) and c.get("type") in ("text", "input_text"):
            parts.append(c.get("text", ""))
    return "".join(parts)


def norm_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if "content" in m:
            m["content"] = text_of(m["content"])
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out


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


LOG_LOCK = threading.Lock()


def log(rec):
    with LOG_LOCK:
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
            return self._json(200, {"object": "list", "data": [{"id": A.model_id, "object": "model", "owned_by": "scoria"}]})
        if self.path.startswith("/health"):
            return self._json(200, {"status": "ok"})
        if self.path.rstrip("/") == "/cache":
            return self._json(200, ENGINE.cache_stats())
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            msgs = norm_messages(body.get("messages", []))
            tools = body.get("tools") or []
            effort = effort_of(body)
            prompt = TOK.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True,
                                             return_dict=True, reasoning_effort=effort, preserve_thinking=True)["input_ids"]
            if prompt and isinstance(prompt[0], list):
                prompt = prompt[0]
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
        max_new = max(1, min(int(max_new), A.ctx - len(prompt) - 1))
        temp = body.get("temperature", GEN.get("temperature", 1.0))
        temp = 0.0 if temp is None else float(temp)
        top_p = float(body.get("top_p", GEN.get("top_p", 1.0)) or 1.0)
        top_k = int(body.get("top_k", GEN.get("top_k", 0)) or 0)
        seed = int(body.get("seed", time.time_ns() & 0xffffffff))
        stream = bool(body.get("stream"))
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if ENGINE.concurrent:
            self._run(prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints)
        else:
            with ENGINE.lock:
                self._run(prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints)

    def _chunk(self, rid, created, delta, finish=None, usage=None):
        obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": A.model_id,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage is not None:
            obj["usage"] = usage
        b = ("data: " + json.dumps(obj) + "\n\n").encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        self.wfile.flush()

    def _run(self, prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints=()):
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
            for kind, val in ENGINE.generate(prompt, max_new, temp, top_p, top_k, seed, prefix_hints, req_id=rid):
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
    print(f"scoria serve on http://{A.host}:{A.port}/v1 ({A.model_id})", flush=True)
    ThreadingHTTPServer((A.host, A.port), H).serve_forever()
