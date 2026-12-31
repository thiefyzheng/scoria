"""Zero-GPU tests for tools/chat_ui.py: import side effects, the page's pure JS stream helpers (SSE framing,
reasoning_content / content / tool_calls delta merging, stats; run under node when available), and the HTTP proxy
(page routing, streaming pass-through, header forwarding, status pass-through, 502 on a dead backend).

Run: python3 -m pytest tests/py -q
"""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")
sys.path.insert(0, TOOLS)
import chat_ui  # noqa: E402

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


# ---------------------------------------------------------------- module / page

def test_import_has_no_side_effects():
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import chat_ui",
                        TOOLS], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and r.stderr == ""


def test_page_structure():
    p = chat_ui.PAGE
    assert p.startswith("<!DOCTYPE html>") and p.rstrip().endswith("</html>")
    assert p.count("<script>") == 1 and p.count("</script>") == 1
    for id_ in ("log", "in", "send", "effort", "temp", "max", "clear", "f"):
        assert f'id="{id_}"' in p
    precision = p.split('id="precision">')[1].split('</select>')[0]
    assert set(re.findall(r'<option value="(\w+)"', precision)) == {"0", "8", "16"}
    assert "/v1/scoria/loader" in p
    # effort values the server understands
    effort = p.split('id="effort">')[1].split('</select>')[0]
    assert set(re.findall(r'<option value="(\w+)"', effort)) == {"none", "low", "medium", "xhigh"}
    assert "/v1/chat/completions" in p and "stream:true" in p


def test_page_innerhtml_is_escaped_markdown_only():
    # innerHTML is only used for clearing ('') or our XSS-escaped renderMd/escHtml output
    script = _script()
    assigns = re.findall(r"innerHTML\s*=\s*([^;}]+)", script)
    assert len(assigns) == 2
    assert assigns[0] == "''"
    assert "renderMd(" in assigns[1] and "escHtml(" in assigns[1]


def test_render_md_formatting_and_xss_safety():
    out = js(
        "R = renderMd('# Title\\n\\n**bold** *em* `<b>x</b>` [ok](https://scoria.wzh.ng) [bad](javascript:alert(1))\\n\\n```py\\n<script>1</script>\\n```\\n\\n- one\\n- two');"
    )
    assert "<h1>Title</h1>" in out
    assert "<strong>bold</strong>" in out and "<em>em</em>" in out
    assert "<code>&lt;b&gt;x&lt;/b&gt;</code>" in out
    assert '<a href="https://scoria.wzh.ng"' in out
    assert 'href="javascript:' not in out
    assert "<script>" not in out and "&lt;script&gt;1&lt;/script&gt;" in out
    assert "<ul><li>one</li><li>two</li></ul>" in out


def test_main_rejects_bad_args():
    with pytest.raises(SystemExit):
        chat_ui.main(["--port", "notanint"])


def _script():
    m = re.search(r"<script>(.*)</script>", chat_ui.PAGE, re.S)
    return m.group(1)


# ---------------------------------------------------------------- JS helpers under node

def js(body):
    """Run the page script (DOM part is skipped: no `document`) followed by `body`; body sets `R`, returned as JSON."""
    src = _script() + "\nlet R=null;\n" + body + "\nprocess.stdout.write(JSON.stringify(R));\n"
    r = subprocess.run([NODE, "-e", src], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def chunk(delta=None, finish=None, usage=None, choices=True):
    o = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    if choices:
        o["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    else:
        o["choices"] = []
    if usage is not None:
        o["usage"] = usage
    return "data: " + json.dumps(o) + "\n\n"


def feed(events, split=None):
    """JS that streams the concatenated SSE text through sseTake/applyEvent, optionally re-split into pieces of
    `split` chars (simulating arbitrary network chunking), then sets R to the final state + derived values."""
    text = "".join(events)
    pieces = [text] if not split else [text[i:i + split] for i in range(0, len(text), split)]
    return f"""
const s=newState();let buf='';
for(const p of {json.dumps(pieces)}){{buf+=p;const [ev,rest]=sseTake(buf);buf=rest;for(const e of ev)applyEvent(s,e)}}
const [ev,rest]=sseTake(buf+'\\n\\n');for(const e of ev)applyEvent(s,e);
R={{state:s,tools:toolCalls(s),msg:assistantMessage(s),fmt:toolCalls(s).map(fmtTool),rest}};"""


@needs_node
def test_js_syntax_whole_script():
    r = subprocess.run([NODE, "--check", "-"], input=_script(), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


@needs_node
def test_sse_take_lf_crlf_multiline_and_rest():
    r = js(r"""
R=[sseTake('data: a\n\ndata: b\n\ndata: par'),
   sseTake('data: a\r\n\r\ndata: b\r\n\r\n'),
   sseTake('data: x\ndata: y\n\n'),
   sseTake(': ping\n\nevent: msg\ndata:{"k":1}\nid: 3\n\n'),
   sseTake('data: a\r'),
   sseTake('data: a\r'+'\n\r\n'),
   sseTake('')]""")
    assert r[0] == [["a", "b"], "data: par"]
    assert r[1] == [["a", "b"], ""]
    assert r[2] == [["x\ny"], ""]
    assert r[3] == [['{"k":1}'], ""]          # comment-only event dropped, non-data fields ignored
    assert r[4] == [[], "data: a\r"]          # trailing CR kept until its LF arrives
    assert r[5] == [["a"], ""]
    assert r[6] == [[], ""]


@needs_node
@pytest.mark.parametrize("split", [None, 1, 7])
def test_reasoning_then_content(split):
    ev = [chunk({"role": "assistant"}), chunk({"reasoning_content": "let me "}), chunk({"reasoning_content": "think"}),
          chunk({"content": "Hello"}), chunk({"content": ", wörld 🌍"}), chunk({}, finish="stop"),
          chunk(usage={"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}, choices=False),
          "data: [DONE]\n\n"]
    r = js(feed(ev, split))
    s = r["state"]
    assert s["reasoning"] == "let me think"
    assert s["content"] == "Hello, wörld 🌍"
    assert s["finish"] == "stop" and s["done"] is True and s["error"] is None
    assert s["usage"]["completion_tokens"] == 4
    assert s["n"] == 4
    assert r["msg"] == {"role": "assistant", "content": "Hello, wörld 🌍"}
    assert r["rest"] == ""


@needs_node
def test_reasoning_alias_field():
    r = js(feed([chunk({"reasoning": "a"}), chunk({"reasoning": "b"}), chunk({"reasoning_content": ""})]))
    assert r["state"]["reasoning"] == "ab"


@needs_node
@pytest.mark.parametrize("split", [None, 3])
def test_tool_call_streamed_in_fragments(split):
    # OpenAI style: first delta carries id + name, later deltas only argument fragments, keyed by index
    ev = [chunk({"role": "assistant", "content": None}),
          chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                                 "function": {"name": "get_weather", "arguments": ""}}]}),
          chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}),
          chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "Paris"}'}}]}),
          chunk({}, finish="tool_calls"), "data: [DONE]\n\n"]
    r = js(feed(ev, split))
    assert r["tools"] == [{"id": "call_a", "type": "function",
                           "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]
    assert r["state"]["finish"] == "tool_calls"
    assert r["state"]["content"] == ""
    assert r["msg"] == {"role": "assistant", "content": "", "tool_calls": r["tools"]}
    assert r["fmt"] == ['get_weather({\n  "city": "Paris"\n})']


@needs_node
def test_parallel_and_whole_tool_calls():
    # scoria serve.py style: each call arrives complete in one delta, with its index
    ev = [chunk({"content": "Checking."}),
          chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                 "function": {"name": "a", "arguments": '{"x":1}'}}]}),
          chunk({"tool_calls": [{"index": 1, "id": "call_2", "type": "function",
                                 "function": {"name": "b", "arguments": "not json"}}]}),
          chunk({"tool_calls": [{"index": 0, "function": {"arguments": ""}}]})]
    r = js(feed(ev))
    assert [t["id"] for t in r["tools"]] == ["call_1", "call_2"]
    assert [t["function"]["name"] for t in r["tools"]] == ["a", "b"]
    assert r["tools"][0]["function"]["arguments"] == '{"x":1}'
    assert r["fmt"][1] == "b(not json)"          # unparsable arguments shown verbatim
    assert r["msg"]["content"] == "Checking." and len(r["msg"]["tool_calls"]) == 2


@needs_node
def test_tool_call_without_index_and_object_arguments():
    ev = [chunk({"tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}}]}),
          chunk({"tool_calls": [{"id": "c1", "function": {"arguments": ""}}]}),
          chunk({"tool_calls": [{"function": {"name": "g", "arguments": "{}"}}]}),
          chunk({"tool_calls": [None, "junk"]})]
    r = js(feed(ev))
    assert [(t["id"], t["function"]["name"], t["function"]["arguments"]) for t in r["tools"]] == \
        [("c1", "f", '{"a":1}'), ("", "g", "{}")]


@needs_node
def test_sparse_tool_index_is_compacted():
    r = js(feed([chunk({"tool_calls": [{"index": 2, "id": "c", "function": {"name": "z", "arguments": "{}"}}]})]))
    assert len(r["tools"]) == 1 and r["tools"][0]["function"]["name"] == "z"


@needs_node
def test_errors_malformed_and_odd_payloads():
    ev = [chunk({"content": "partial"}), "data: {not json\n\n", "data: 42\n\n", "data: null\n\n",
          'data: {"choices": null}\n\n', 'data: {"no_choices": true}\n\n',
          'data: {"error": {"message": "boom", "type": "server_error"}}\n\n']
    r = js(feed(ev))
    assert r["state"]["content"] == "partial"
    assert r["state"]["error"] == "boom"
    r = js(feed(['data: {"error": "plain"}\n\n', 'data: {"error": {"code": 3}}\n\n']))
    assert r["state"]["error"] == '{"code":3}'


@needs_node
def test_empty_reply_not_added_to_history():
    r = js("const s=newState();applyEvent(s,'[DONE]');R=[toolCalls(s).length, s.content, s.done]")
    assert r == [0, "", True]


@needs_node
def test_stats_line_tolerates_partial_usage():
    r = js("""
const a=newState();a.n=3;
const b=newState();b.usage={prompt_tokens:10,completion_tokens:20};b.finish='length';
const c=newState();c.usage={prompt_tokens:10,completion_tokens:8,prompt_tokens_details:{cached_tokens:6}};c.finish='tool_calls';
R=[statsLine(a,0,null,1000),statsLine(b,0,500,2500),statsLine(c,0,1000,2000)]""")
    assert r[0] == "first token 1.00 s · 3 tok · – tok/s"
    assert r[1] == "10 prompt tok (0 cached) · first token 0.50 s · 20 tok · 10.0 tok/s · truncated (max tokens)"
    assert r[2] == "10 prompt tok (6 cached) · first token 1.00 s · 8 tok · 8.0 tok/s · tool call"


# ---------------------------------------------------------------- proxy

class Backend:
    """Fake scoria server on an ephemeral port; records requests and streams SSE in delayed pieces."""

    def __init__(self):
        self.requests = []
        self.aborted = threading.Event()
        outer = self

        class B(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests.append(("GET", self.path, dict(self.headers), b""))
                body = json.dumps({"object": "list", "data": [{"id": "scoria"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append(("POST", self.path, dict(self.headers), body))
                if json.loads(body or b"{}").get("bad"):
                    err = b'{"error":{"message":"bad request"}}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for piece in outer.pieces:
                        self.wfile.write(piece)
                        self.wfile.flush()
                        time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError):
                    outer.aborted.set()   # the proxy hung up on us
                self.close_connection = True

        self.pieces = [chunk({"reasoning_content": "hm"}).encode(), chunk({"content": "hi"}).encode()[:10],
                       chunk({"content": "hi"}).encode()[10:], b"data: [DONE]\n\n"]
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), B)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def backend():
    b = Backend()
    yield b
    b.close()


def start_ui(backend_url):
    srv = chat_ui.make_server("127.0.0.1", 0, backend_url)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def ui(backend):
    srv = start_ui(f"http://127.0.0.1:{backend.port}")
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def test_serves_page(ui):
    for path in ("/", "/index.html", "/chat", "/?x=1"):
        r, data = req(ui, "GET", path)
        assert r.status == 200
        assert r.getheader("Content-Type").startswith("text/html")
        assert data.decode() == chat_ui.PAGE


def test_serves_favicon_svg(ui):
    r, data = req(ui, "GET", "/favicon.svg")
    assert r.status == 200
    assert r.getheader("Content-Type") == "image/svg+xml"
    assert b"<svg" in data and b"Scoria Logo" in data


def test_unknown_paths_404(ui, backend):
    assert req(ui, "GET", "/favicon.ico")[0].status == 404
    assert req(ui, "POST", "/other", body=b"{}")[0].status == 404
    assert backend.requests == []


def test_proxies_get(ui, backend):
    r, data = req(ui, "GET", "/v1/models")
    assert r.status == 200 and json.loads(data)["data"][0]["id"] == "scoria"
    assert backend.requests[0][:2] == ("GET", "/v1/models")


def test_proxies_streaming_post_and_headers(ui, backend):
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
    r, data = req(ui, "POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "Authorization": "Bearer k", "Cookie": "secret"})
    assert r.status == 200
    assert r.getheader("Content-Type") == "text/event-stream"
    assert r.getheader("Cache-Control") == "no-cache"
    assert data == b"".join(backend.pieces)
    method, path, hdrs, got = backend.requests[0]
    assert (method, path, got) == ("POST", "/v1/chat/completions", body)
    assert hdrs.get("Authorization") == "Bearer k"
    assert "Cookie" not in hdrs


def test_stream_arrives_incrementally(ui, backend):
    backend.pieces = [b"data: 1\n\n", b"data: 2\n\n"]
    orig = backend.pieces
    gate = threading.Event()

    def slow():   # second piece only after the client saw the first
        yield orig[0]
        gate.wait(5)
        yield orig[1]
    backend.pieces = slow()
    c = http.client.HTTPConnection("127.0.0.1", ui, timeout=10)
    c.request("POST", "/v1/chat/completions", body=b"{}")
    r = c.getresponse()
    assert r.read1(100) == b"data: 1\n\n"
    gate.set()
    assert r.read() == b"data: 2\n\n"
    c.close()


def test_status_passthrough(ui):
    r, data = req(ui, "POST", "/v1/chat/completions", body=b'{"bad": true}')
    assert r.status == 400 and json.loads(data)["error"]["message"] == "bad request"


def test_backend_path_prefix(backend):
    srv = start_ui(f"http://127.0.0.1:{backend.port}/api/")
    try:
        req(srv.server_address[1], "GET", "/v1/models")
        assert backend.requests[0][1] == "/api/v1/models"
    finally:
        srv.shutdown()
        srv.server_close()


def test_dead_backend_gives_502():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()   # nothing listens here now
    srv = start_ui(f"http://127.0.0.1:{port}")
    try:
        r, data = req(srv.server_address[1], "POST", "/v1/chat/completions", body=b"{}")
        assert r.status == 502
        assert json.loads(data)["error"]["type"] == "proxy_error"
    finally:
        srv.shutdown()
        srv.server_close()


def test_client_disconnect_mid_stream_aborts_backend(ui, backend):
    backend.pieces = [b"data: %d\n\n" % i for i in range(200)]
    s = socket.create_connection(("127.0.0.1", ui))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
    s.recv(64)
    s.close()
    # the proxy notices on its next write and closes the backend connection, so the backend stops generating
    assert backend.aborted.wait(5)
    r, data = req(ui, "GET", "/")   # and the UI server keeps serving
    assert r.status == 200


@pytest.mark.parametrize("method,path", [
    ("POST", "/v1/../unload"),
    ("GET", "/v1/../health"),
    ("POST", "/v1/%2e%2e/unload"),
    ("GET", "/v1/a/../../cache"),
])
def test_path_traversal_rejected(ui, backend, method, path):
    r, _ = req(ui, method, path, body=(b"{}" if method == "POST" else None))
    assert r.status == 404
    assert backend.requests == []


def test_new_chat_gen_guard_present():
    script = _script()
    assert "chatGen++" in script and "if(gen===chatGen)" in script


def test_loader_custom_path_and_auto_open_markup():
    p = chat_ui.PAGE
    assert 'id="customPath"' in p
    assert '<select id="weights"></select>' in p
    assert "Select a model to load" in p
    assert "shouldAutoOpenLoader" in p


@needs_node
def test_loader_helpers_payload_and_auto_open():
    r = js("""
R = {
  dropdown: loaderPayload('2', '   ', '8192', '8'),
  custom: loaderPayload('2', ' /models/foo.gguf ', '4096', '0'),
  openUnloaded: shouldAutoOpenLoader({loaded: false, model: -1}),
  closedUnloadedSelected: shouldAutoOpenLoader({loaded: false, model: 0}),
  closedLoaded: shouldAutoOpenLoader({loaded: true, model: 0}),
  closedNull: shouldAutoOpenLoader(null),
};""")
    assert r["dropdown"] == {"ctx": 8192, "kv": 8, "model": 2}
    assert r["custom"] == {"ctx": 4096, "kv": 0, "path": "/models/foo.gguf"}
    assert r["openUnloaded"] is True
    assert r["closedUnloadedSelected"] is False
    assert r["closedLoaded"] is False
    assert r["closedNull"] is False


@needs_node
def test_loader_sync_arch_bounds():
    r = js("""
R = {
  nano: syncArchBounds('nemochonk', 65536, 8),
  nanoLong: syncArchBounds('nemochonk', 1048576, 8),
  nanoSmall: syncArchBounds('nemochonk', 1024, 16),
  glimmer: syncArchBounds('muse-glimmer', 65536, 8),
  qwen: syncArchBounds('qwen4exp', 0, 0),
};""")
    assert r["nano"] == {"ctx": 65536, "kv": 0, "max": 524288}
    assert r["nanoLong"] == {"ctx": 524288, "kv": 0, "max": 524288}
    assert r["nanoSmall"] == {"ctx": 1024, "kv": 0, "max": 524288}
    assert r["glimmer"] == {"ctx": 65536, "kv": 8, "max": 1048576}
    assert r["qwen"] == {"ctx": 65536, "kv": 0, "max": 1048576}

