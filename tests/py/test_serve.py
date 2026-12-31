"""Zero-GPU tests for tools/serve.py: stream phase splitting, stop sequences, tool-call parsing, message
normalisation, SSE framing, engine drain and client-disconnect handling.

Run: python3 -m pytest tests/py -q
"""
import io
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import serve  # noqa: E402  (import must not need a GPU, tokenizer or checkpoint)

THINK_C, TOOL_O, IM_END = 9001, 9002, serve.IM_END


class FakeTok:
    """Token id -> string; ids >= 1000 not in SPECIAL decode to chr(id - 1000) so text can be fed char by char."""
    SPECIAL = {THINK_C: "</think>", TOOL_O: "<tool_call>", IM_END: "<|im_end|>"}

    def decode(self, ids):
        return "".join(self.SPECIAL.get(i, chr(i - 1000) if i >= 1000 else f"<{i}>") for i in ids)


def ids(text):
    """Encode text one char per token; '<tool_call>' becomes the special TOOL_O token like the real tokenizer."""
    out = []
    parts = text.split("<tool_call>")
    for k, p in enumerate(parts):
        if k:
            out.append(TOOL_O)
        out += [1000 + ord(c) for c in p]
    return out


def mk(thinking=False, stop=None, tools=None):
    return serve.Stream(thinking, stop=stop, tools=tools, tok=FakeTok(), think_c=THINK_C, tool_o=TOOL_O)


def run(st, toks, chunk=1):
    out = []
    for i in range(0, len(toks), chunk):
        out += st.feed(toks[i:i + chunk])
        if st.stopped:
            break
    return out + st.finish()


def joined(items, field):
    return "".join(v for f, v in items if f == field)


# ----------------------------------------------------------------------------------------------- Stream phases
def test_think_then_content():
    st = mk(thinking=True)
    out = run(st, ids("plan it") + [THINK_C] + ids("Answer.") + [IM_END])
    assert joined(out, "reasoning_content") == "plan it"
    assert joined(out, "content") == "Answer."
    assert st.counts == {"think": 8, "content": 7, "tool": 0}
    assert not st.stopped


def test_no_thinking_content_only():
    out = run(mk(), ids("hello"))
    assert joined(out, "content") == "hello" and not joined(out, "reasoning_content")


def test_eos_tokens_are_dropped():
    out = run(mk(), ids("a") + [IM_END] + ids("b"))
    assert joined(out, "content") == "ab"


# ----------------------------------------------------------------------------------------------- stop sequences
def test_norm_stop():
    assert serve.norm_stop(None) == []
    assert serve.norm_stop("x") == ["x"]
    assert serve.norm_stop(["a", "", "a", "b"]) == ["a", "b"]
    with pytest.raises(ValueError):
        serve.norm_stop(["1", "2", "3", "4", "5"])
    with pytest.raises(ValueError):
        serve.norm_stop([1])
    with pytest.raises(ValueError):
        serve.norm_stop({"a": 1})


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 100])
def test_stop_never_leaks_across_token_boundaries(chunk):
    st = mk(stop=["END"])
    out = run(st, ids("abc ENxEND tail"), chunk)
    assert joined(out, "content") == "abc ENx"
    assert st.stopped and st.matcher.hit == "END"


def test_stop_partial_prefix_released_at_finish():
    st = mk(stop=["###"])
    out = run(st, ids("value ##"))
    assert joined(out, "content") == "value ##" and not st.stopped


def test_stop_earliest_of_several_wins():
    m = serve.StopMatcher(["world", "lo w"])
    assert m.feed("hello world") == "hel" and m.hit == "lo w"
    assert m.feed("more") == "" and m.flush() == ""


def test_stop_overlapping_holdback():
    m = serve.StopMatcher(["abab"])
    emitted = "".join(m.feed(c) for c in "xabaabab")
    assert emitted == "xaba" and m.hit == "abab"


def test_stop_holdback_is_minimal():
    m = serve.StopMatcher(["</end>"])
    assert m.feed("a <") == "a "
    assert m.feed("/e") == ""
    assert m.feed("x") == "</ex"
    assert m.held == ""


def test_stop_does_not_apply_to_reasoning():
    st = mk(thinking=True, stop=["STOP"])
    out = run(st, ids("STOP thinking") + [THINK_C] + ids("ok STOP no"))
    assert joined(out, "reasoning_content") == "STOP thinking"
    assert joined(out, "content") == "ok "
    assert st.stopped


def test_stop_n_used_counts_consumed_tokens():
    st = mk(stop=["X"])
    run(st, ids("abXcdef"), chunk=100)
    assert st.n_used == 3


# ----------------------------------------------------------------------------------------------- tool calls
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                     "zip": {"type": "string"}}}}}]


def test_parse_json_tool_block():
    tc = serve.parse_tool_block('\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n')
    assert tc == {"name": "get_weather", "arguments": '{"city": "Paris"}'}


def test_parse_xml_tool_block_with_schema_coercion():
    block = "\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n" \
            "<parameter=zip>\n10001\n</parameter>\n</function>\n"
    tc = serve.parse_tool_block(block, TOOLS)
    assert tc["name"] == "get_weather"
    assert json.loads(tc["arguments"]) == {"city": "New York", "days": 3, "zip": "10001"}


def test_parse_xml_without_schema_guesses_json():
    tc = serve.parse_tool_block("<function=f><parameter=n>\n2\n</parameter><parameter=s>\nhi\n</parameter></function>")
    assert json.loads(tc["arguments"]) == {"n": 2, "s": "hi"}


@pytest.mark.parametrize("bad", ['{"name": "f", "arguments": {', '{"arguments": {}}', "just text", "<function=>x"])
def test_parse_malformed_tool_block(bad):
    assert serve.parse_tool_block(bad) is None


PI_TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "path": {"type": "string"}}}}} for n in ("read", "bash", "edit", "write")]


def test_tool_name_case_mapped_to_request_tools():
    tc = serve.parse_tool_block("<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>", PI_TOOLS)
    assert tc["name"] == "bash" and json.loads(tc["arguments"]) == {"command": "ls"}
    tc = serve.parse_tool_block('{"name": "Write", "arguments": {"path": "a"}}', PI_TOOLS)
    assert tc["name"] == "write"


def test_unknown_tool_name_left_alone():
    tc = serve.parse_tool_block("<function=shell><parameter=command>ls</parameter></function>", PI_TOOLS)
    assert tc["name"] == "shell"   # not a case variant: the client reports it, we don't guess
    assert serve.parse_tool_block("<function=Bash><parameter=command>ls</parameter></function>")["name"] == "Bash"


def test_bare_function_markup_recovered():
    # seen from the model on Pi traffic: `<tool_call>=Bash> <parameter=...` with the `<function` lost
    text = "Let me test:<tool_call>=Bash> <parameter=command> pwd; whoami </parameter> </function> </tool_call>"
    content, calls = serve.split_tool_calls(text, PI_TOOLS)
    assert content == "Let me test:" and calls[0]["name"] == "bash"
    assert json.loads(calls[0]["arguments"])["command"].strip() == "pwd; whoami"


def test_bare_markup_with_nested_function_tag_in_value():
    tc = serve.parse_tool_block("=Write> <parameter=path>a.md</parameter> <parameter=content>use <function=bar> "
                                "markup</parameter>", PI_TOOLS)
    assert tc["name"] == "write"
    assert json.loads(tc["arguments"]) == {"path": "a.md", "content": "use <function=bar> markup"}


def test_fix_name_none_and_duplicate_tools():
    assert serve._fix_name(None, PI_TOOLS) is None
    dup = PI_TOOLS + [PI_TOOLS[1]]   # the same tool listed twice by the client
    assert serve._fix_name("Bash", dup) == "bash"
    both = PI_TOOLS + [{"type": "function", "function": {"name": "BASH"}}]   # truly ambiguous: left alone
    assert serve._fix_name("Bash", both) == "Bash"


def test_split_tool_calls_nonstreaming():
    text = 'Let me check.\n<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>\n' \
           '<tool_call>\n{"name": "b", "arguments": {"x": 1}}\n</tool_call>'
    content, calls = serve.split_tool_calls(text)
    assert content == "Let me check."
    assert [c["name"] for c in calls] == ["a", "b"] and json.loads(calls[1]["arguments"]) == {"x": 1}


def test_split_tool_calls_malformed_kept_as_content():
    text = "pre <tool_call>{broken json</tool_call> post"
    content, calls = serve.split_tool_calls(text)
    assert calls == [] and content == text


def test_stream_emits_tool_calls_incrementally():
    st = mk(tools=TOOLS)
    toks = ids('Checking.<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>\n'
               '<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>')
    first_call_at = None
    out = []
    for k in range(len(toks)):
        got = st.feed(toks[k:k + 1])
        if first_call_at is None and any(f == "tool_call" for f, _ in got):
            first_call_at = k
        out += got
    out += st.finish()
    calls = [v for f, v in out if f == "tool_call"]
    assert [c["index"] for c in calls] == [0, 1]
    assert all(c["type"] == "function" and c["id"].startswith("call_") for c in calls)
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Oslo"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"days": 2}
    assert first_call_at is not None and first_call_at < len(toks) // 2 + 20  # emitted before generation ended
    assert joined(out, "content") == "Checking."
    assert st.counts["tool"] > 0 and st.tool_calls == calls


def test_stream_tool_held_stop_prefix_flushed_before_tool():
    st = mk(stop=["<<"])
    out = run(st, ids('x <<y'))
    assert joined(out, "content") == "x " and st.stopped
    st = mk(stop=["!!"])
    out = run(st, ids('hi !<tool_call>{"name": "f", "arguments": {}}</tool_call>'))
    assert [f for f, _ in out] == ["content"] * 4 + ["tool_call"]   # held "!" released before the tool call
    assert joined(out, "content") == "hi !"


def test_stream_malformed_tool_surfaces_as_content():
    st = mk()
    out = run(st, ids("<tool_call>{oops}</tool_call>"))
    assert st.tool_calls == [] and joined(out, "content") == "<tool_call>{oops}</tool_call>"


def test_stream_unterminated_tool_surfaces_at_finish():
    st = mk()
    out = run(st, ids('<tool_call>{"name": "f", "argu'))
    assert st.tool_calls == [] and joined(out, "content") == '<tool_call>{"name": "f", "argu'


# ----------------------------------------------------------------------------------------------- request helpers
def test_extract_content_text_parts():
    assert serve.extract_content_and_images(None, []) is None
    assert serve.extract_content_and_images("s", []) == "s"
    parts = [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}, {"type": "other"}, "junk"]
    assert serve.extract_content_and_images(parts, []) == "ab"


def test_extract_content_images(monkeypatch):
    parts = [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:x"}},
             {"type": "input_image", "image_url": "http://y"}]
    monkeypatch.setattr(serve, "VISION", None)
    monkeypatch.setattr(serve, "VISION_SWAP", 0)
    imgs = []
    assert serve.extract_content_and_images(parts, imgs) == [{"type": "text", "text": "see"}] and imgs == []
    monkeypatch.setattr(serve, "VISION", object())
    imgs = []
    out = serve.extract_content_and_images(parts, imgs)
    assert out == [{"type": "text", "text": "see"}, {"type": "image"}, {"type": "image"}]
    assert imgs == ["data:x", "http://y"]


def test_norm_messages():
    msgs = [{"role": "developer", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": "a", "reasoning": "r"}]
    out, imgs = serve.norm_messages(msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1]["content"] == "q"
    assert out[2]["reasoning_content"] == "r" and "reasoning" not in out[2]
    assert msgs[0]["role"] == "developer" and imgs == []   # input not mutated


def test_effort_of(monkeypatch):
    monkeypatch.setattr(serve.A, "effort", "high")
    assert serve.effort_of({}) == "high"
    assert serve.effort_of({"reasoning_effort": "minimal"}) == "low"
    assert serve.effort_of({"reasoning_effort": "none"}) == "off"
    assert serve.effort_of({"reasoning_effort": "xhigh"}) == "xhigh"
    assert serve.effort_of({"reasoning_effort": "low", "reasoning": {"effort": "medium"}}) == "high"
    assert serve.effort_of({"reasoning_effort": "bogus"}) == "high"
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    assert serve.effort_of({"reasoning_effort": "off"}) == "low"
    assert serve.effort_of({"reasoning": {"effort": "none"}}) == "low"
    assert serve.effort_of({"reasoning_effort": "xhigh"}) == "max"


def test_sse_chunk_bytes_framing():
    b = serve.sse_chunk_bytes("id1", 5, "m", {"content": "hé"}, finish="stop", usage={"total_tokens": 3})
    size, rest = b.split(b"\r\n", 1)
    payload = rest[:-2]
    assert rest.endswith(b"\r\n") and int(size, 16) == len(payload)
    assert payload.startswith(b"data: ") and payload.endswith(b"\n\n")
    obj = json.loads(payload[6:])
    assert obj["object"] == "chat.completion.chunk" and obj["model"] == "m"
    assert obj["choices"] == [{"index": 0, "delta": {"content": "hé"}, "finish_reason": "stop"}]
    assert obj["usage"] == {"total_tokens": 3}
    assert "usage" not in json.loads(serve.sse_chunk_bytes("i", 0, "m", {})[serve.sse_chunk_bytes("i", 0, "m", {}).index(b"data: ") + 6:-4])
    assert serve.SSE_DONE.endswith(b"0\r\n\r\n") and b"data: [DONE]" in serve.SSE_DONE


# ----------------------------------------------------------------------------------------------- engine + handler
class FakeProc:
    def __init__(self, lines):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(lines))

    def poll(self):
        return None


def fake_engine(lines):
    e = serve.Engine.__new__(serve.Engine)
    e.p, e.ctx, e.phase, e.phase_detail, e.phase_since, e.last_used = FakeProc(lines), 4096, "idle", {}, 0, 0
    import threading
    e.lock = threading.Lock()
    e.last_drained = None
    return e


ENGINE_LINES = ["R 0 3 1.0\n", "T 1065 1066\n", "T 1067 1068\n", "T 1069\n", "D length 5 2.0 3\n", "S 1 2 3 4 5 6\n"]


def test_engine_generate_full():
    e = fake_engine(ENGINE_LINES)
    evs = list(e.generate([1, 2, 3], 5, 0.0, 1.0, 0, 1))
    assert [k for k, _ in evs] == ["R", "T", "T", "T", "D"] and e.phase == "idle"
    assert e.p.stdout.readline().startswith("S ")


def test_engine_generate_early_close_drains():
    e = fake_engine(ENGINE_LINES)
    g = e.generate([1, 2, 3], 5, 0.0, 1.0, 0, 1)
    next(g), next(g)
    g.close()
    assert e.phase == "idle"
    assert e.p.stdout.readline().startswith("S "), "tail of the abandoned request must be consumed"
    assert "C\n" in e.p.stdin.getvalue(), "early close must send cancel 'C' to scoria-serve"


class FakeSock(io.BytesIO):
    def __init__(self, fail_after=None):
        super().__init__()
        self.writes, self.fail_after = 0, fail_after

    def write(self, b):
        self.writes += 1
        if self.fail_after is not None and self.writes > self.fail_after:
            raise BrokenPipeError(32, "Broken pipe")
        return super().write(b)


def mk_handler(sock):
    h = serve.H.__new__(serve.H)
    h.wfile, h.request_version, h.requestline, h.close_connection = sock, "HTTP/1.1", "POST", False
    h.client_address, h.command = ("127.0.0.1", 0), "POST"
    return h


@pytest.fixture
def served(monkeypatch, tmp_path):
    monkeypatch.setattr(serve.A, "log", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(serve, "TOK", FakeTok())
    monkeypatch.setattr(serve, "THINK_C", THINK_C)
    monkeypatch.setattr(serve, "TOOL_O", TOOL_O)
    monkeypatch.setattr(serve, "Q", None)

    def go(text, stream, stop=None, fail_after=None, reason="stop"):
        toks = ids(text)
        lines = ["R 0 3 1.0\n"] + [f"T {t}\n" for t in toks] + [f"D {reason} {len(toks)} 2.0 3\n", "S 1 2 3 4 5 6\n"]
        e = fake_engine(lines)
        monkeypatch.setattr(serve, "ENGINE", e)
        sock = FakeSock(fail_after)
        h = mk_handler(sock)
        h._run([1, 2, 3], False, 100, 0.0, 1.0, 0, 1, stream, "rid", 0, {}, stop=stop)
        return h, sock.getvalue(), e

    return go


def sse_events(raw):
    evs = []
    for line in raw.split(b"\n"):
        if line.startswith(b"data: {"):
            evs.append(json.loads(line[6:]))
    return evs


def test_run_nonstream_stop(served):
    h, raw, e = served("Hello STOP world", stream=False, stop=["STOP"])
    body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
    ch = body["choices"][0]
    assert ch["message"]["content"] == "Hello " and ch["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == len("Hello STOP")
    assert e.p.stdout.readline().startswith("S ") and e.phase == "idle"


def test_run_stream_stop_and_done(served):
    h, raw, e = served("abcXYZdef", stream=True, stop="XYZ")
    evs = sse_events(raw)
    text = "".join(ev["choices"][0]["delta"].get("content", "") for ev in evs)
    assert text == "abc" and evs[-1]["choices"][0]["finish_reason"] == "stop"
    assert raw.endswith(serve.SSE_DONE) and e.p.stdout.readline().startswith("S ")


def test_run_stream_tool_calls(served):
    h, raw, e = served('ok<tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>', stream=True)
    evs = sse_events(raw)
    tcs = [tc for ev in evs for tc in ev["choices"][0]["delta"].get("tool_calls", [])]
    assert len(tcs) == 1 and tcs[0]["index"] == 0 and tcs[0]["function"]["name"] == "f"
    assert evs[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_run_nonstream_tool_calls(served):
    h, raw, e = served('<tool_call>{"name": "f", "arguments": {}}</tool_call>', stream=False, reason="stop")
    ch = json.loads(raw.split(b"\r\n\r\n", 1)[1])["choices"][0]
    assert ch["finish_reason"] == "tool_calls" and ch["message"]["content"] is None
    assert ch["message"]["tool_calls"][0]["function"] == {"name": "f", "arguments": "{}"}
    assert "index" not in ch["message"]["tool_calls"][0]


def test_run_length_finish(served):
    h, raw, e = served("abc", stream=False, reason="length")
    assert json.loads(raw.split(b"\r\n\r\n", 1)[1])["choices"][0]["finish_reason"] == "length"


def test_run_client_disconnect_is_clean(served, capsys):
    h, raw, e = served("a long reply " * 5, stream=True, fail_after=6)
    err = capsys.readouterr().err
    assert "Traceback" not in err and "client disconnected" in err
    assert h.close_connection is True
    assert e.phase == "idle" and e.p.stdout.readline().startswith("S "), "engine must be drained after disconnect"


# ----------------------------------------------------------------------------------------------- think budget
NOTE_IDS = ids("|NOTE|") + [THINK_C]


def tl(text):
    """One engine T line per char of text."""
    return [f"T {t}\n" for t in ids(text)]


@pytest.fixture
def budget_env(monkeypatch, tmp_path):
    """Drives H._run against a fake engine whose stdout holds every pass's lines in order (incl. drained tails)."""
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(serve.A, "log", str(log))
    monkeypatch.setattr(serve.A, "think_budget", 0)
    monkeypatch.setattr(serve, "TOK", FakeTok())
    monkeypatch.setattr(serve, "THINK_C", THINK_C)
    monkeypatch.setattr(serve, "TOOL_O", TOOL_O)
    monkeypatch.setattr(serve, "Q", None)
    monkeypatch.setattr(serve, "THINK_BUDGET_IDS", NOTE_IDS)

    def go(e, prompt, thinking, body, max_new=100, stop=None):
        monkeypatch.setattr(serve, "ENGINE", e)
        sock = FakeSock()
        mk_handler(sock)._run(prompt, thinking, max_new, 0.0, 1.0, 0, 1, False, "rid", 0, body, stop=stop)
        resp = json.loads(sock.getvalue().split(b"\r\n\r\n", 1)[1])
        recs = [json.loads(x) for x in log.read_text().splitlines()]
        return resp, recs[-1]

    return go


def g_lines(e):
    """The token lists of every G command sent to the engine: [max_new, ..., n_prompt, *prompt] -> (max_new, prompt)."""
    out = []
    for line in e.p.stdin.getvalue().splitlines():
        if line.startswith("G "):
            f = [int(x) if x.lstrip("-").isdigit() else x for x in line.split()[1:]]
            n_stops = f[5]
            out.append((f[0], f[7 + n_stops:]))
    return out


def test_think_budget_caps_reasoning_and_resumes(budget_env):
    # pass 1: budget 5 is hit after "abcde"; the cancel lands one token late ("f" is drained with the D line)
    lines = ["R 0 3 1.0\n"] + tl("abcde") + tl("f") + ["D cancel 6 2.0 6\n"]
    # pass 2 (resume): engine reuses prompt + "abcdef" from KV, prefills only the note, then answers
    lines += ["R 9 7 0.5\n"] + tl("Answer") + [f"T {IM_END}\n", "D stop 7 1.0 7\n", "S 1 2 3 4 5 6\n"]
    e = fake_engine(lines)
    resp, rec = budget_env(e, [1, 2, 3], True, {"think_budget": 5}, max_new=100)
    msg, ch = resp["choices"][0]["message"], resp["choices"][0]
    assert msg["reasoning_content"] == "abcdef|NOTE|"
    assert msg["content"] == "Answer" and ch["finish_reason"] == "stop"
    gs = g_lines(e)
    assert len(gs) == 2
    assert gs[0] == (100, [1, 2, 3])
    gen1 = ids("abcdef") + NOTE_IDS
    assert gs[1] == (100 - len(gen1), [1, 2, 3] + gen1), "resume must send prompt + reasoning + note + </think>"
    assert rec["think_capped"] is True and rec["resume_reused"] == 9
    assert rec["n_gen"] == 6 + 7 and rec["steps"] == 6 + 7
    assert resp["usage"]["completion_tokens"] == len(gen1) + len("Answer") + 1
    assert e.last_drained is None and e.p.stdout.readline().startswith("S ")


def test_think_budget_tail_already_closed_think_injects_nothing(budget_env):
    # the drained tail contains </think> itself: no note is injected, the resume just continues the answer
    lines = ["R 0 3 1.0\n"] + tl("abc") + [f"T {THINK_C}\n", "D cancel 4 2.0 4\n"]
    lines += ["R 7 0 0.1\n"] + tl("ok") + ["D stop 2 1.0 2\n"]
    e = fake_engine(lines)
    resp, rec = budget_env(e, [1, 2, 3], True, {"think_budget": 3})
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "abc" and msg["content"] == "ok"
    assert "think_capped" not in rec
    assert g_lines(e)[1][1] == [1, 2, 3] + ids("abc") + [THINK_C]


@pytest.mark.parametrize("cli,body", [(0, {"think_budget": -1}), (-3, {}), (-3, {"think_budget": "bogus"})])
def test_negative_think_budget_is_disabled(budget_env, monkeypatch, cli, body):
    monkeypatch.setattr(serve.A, "think_budget", cli)
    lines = ["R 0 3 1.0\n"] + tl("long reasoning") + [f"T {THINK_C}\n"] + tl("Done") + ["D stop 19 2.0 19\n",
                                                                                         "S 1 2 3 4 5 6\n"]
    e = fake_engine(lines)
    resp, rec = budget_env(e, [1, 2, 3], True, body)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "long reasoning" and msg["content"] == "Done"
    assert len(g_lines(e)) == 1 and "C\n" not in e.p.stdin.getvalue(), "a negative budget must not cancel/resume"
    assert "think_capped" not in rec and e.p.stdout.readline().startswith("S ")


@pytest.mark.parametrize("end", ["E cancelled\n", ""])
def test_drain_clears_stale_last_drained(end):
    e = fake_engine(["T 1065\n", end] if end else ["T 1065\n"])
    e.last_drained = {"toks": [1, 2], "n_gen": 2, "decode_ms": 1.0, "steps": 2}
    e._drain_locked()
    assert e.last_drained is None, "a drain that ends on E / EOF must not leave an older request's tail behind"


def test_stale_last_drained_does_not_leak_across_cancelled_request(budget_env):
    # request A: plain reply cancelled by a stop string; its drain stores tail "QR" in last_drained
    lines = ["R 0 2 1.0\n"] + tl("hiXY") + tl("QR") + ["D cancel 6 1.0 6\n"]
    # request B: think budget 3 hit after "xyz"; this drain ends on E (no D), so it has no tail of its own
    lines += ["R 0 3 1.0\n"] + tl("xyz") + ["E cancelled\n"]
    lines += ["R 0 10 1.0\n"] + tl("Fine") + ["D stop 4 1.0 4\n", "S 1 2 3 4 5 6\n"]
    e = fake_engine(lines)
    resp_a, _ = budget_env(e, [7, 8], False, {}, stop=["XY"])
    assert resp_a["choices"][0]["message"]["content"] == "hi"
    resp_b, rec_b = budget_env(e, [1, 2, 3], True, {"think_budget": 3})
    msg = resp_b["choices"][0]["message"]
    assert msg["reasoning_content"] == "xyz|NOTE|", "request A's drained tail leaked into request B"
    assert msg["content"] == "Fine"
    assert g_lines(e)[2][1] == [1, 2, 3] + ids("xyz") + NOTE_IDS
    assert rec_b["n_gen"] == 4, "request A's cancelled-pass stats must not be added to request B"
    assert e.p.stdout.readline().startswith("S ")


# ----------------------------------------------------------------------------------------------- regressions
def test_log_creates_missing_parent_dir(monkeypatch, tmp_path):
    p = tmp_path / "nested" / "sub" / "serve-log.jsonl"
    monkeypatch.setattr(serve.A, "log", str(p))
    serve.log({"t": 1, "ok": True})
    assert json.loads(p.read_text().strip()) == {"t": 1, "ok": True}


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/img.png", "javascript:alert(1)", "/etc/hosts"])
def test_load_pil_image_rejects_non_http_schemes(url):
    with pytest.raises(ValueError, match="unsupported image URL scheme"):
        serve.load_pil_image(url)


def test_post_seed_null_and_bad_sampling_params(monkeypatch, tmp_path):
    monkeypatch.setattr(serve.A, "log", str(tmp_path / "log.jsonl"))
    tok = FakeTok()
    tok.apply_chat_template = lambda *a, **kw: {"input_ids": [1, 2, 3]}
    monkeypatch.setattr(serve, "TOK", tok)
    monkeypatch.setattr(serve, "THINK_C", THINK_C)
    monkeypatch.setattr(serve, "TOOL_O", TOOL_O)
    monkeypatch.setattr(serve, "Q", None)

    def post(payload):
        raw_body = json.dumps(payload).encode()
        e = fake_engine(["R 0 3 1.0\n", "T 1065\n", "D stop 1 1.0 1\n"])
        monkeypatch.setattr(serve, "ENGINE", e)
        sock = FakeSock()
        h = mk_handler(sock)
        h.path = "/v1/chat/completions"
        h.headers = {"Content-Length": str(len(raw_body))}
        h.rfile = io.BytesIO(raw_body)
        h.do_POST()
        head, body = sock.getvalue().split(b"\r\n\r\n", 1)
        status = int(head.split(b" ", 2)[1])
        return status, json.loads(body)

    status, data = post({"messages": [{"role": "user", "content": "hi"}], "seed": None})
    assert status == 200 and data["choices"][0]["message"]["content"] == "A"

    for bad in ({"max_tokens": "abc"}, {"temperature": "hot"}, {"top_p": "nope"}, {"top_k": "x"}, {"seed": "bad"}):
        st, err = post({"messages": [{"role": "user", "content": "hi"}], **bad})
        assert st == 400 and "invalid sampling parameter" in err["error"]["message"]


def test_cache_stats_handles_oserror_and_empty_line():
    e = fake_engine(["\n"])
    assert e.cache_stats()["loaded"] is False

    class BrokenStdin:
        def write(self, _):
            raise BrokenPipeError("broken")

        def flush(self):
            pass

    e2 = fake_engine([])
    e2.p.stdin = BrokenStdin()
    res = e2.cache_stats()
    assert res["loaded"] is False and "pipe error" in res["error"]


# ----------------------------------------------------------------------------------------------- CLI / Engine cmd
def test_cli_defaults_and_help(monkeypatch, capsys):
    monkeypatch.setenv("SCORIA_CACHE_DIR", "/tmp/scoria-cache-test")
    a = serve.build_parser().parse_args(["model.scoria"])
    assert a.port == 8090
    assert a.kv_stream is None
    assert a.mtp is None
    assert a.draft_vocab.endswith(os.path.join("data", "draft-vocab", "qwen4-mtp.txt")) and os.path.exists(a.draft_vocab)
    assert a.cache_dir == "/tmp/scoria-cache-test"

    with pytest.raises(SystemExit) as exc:
        serve.build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "OpenAI-compatible HTTP chat server" in out
    assert "(default: 8090)" in out
    assert "--no-kv-stream" in out
    assert "--mtp" in out
    assert "--draft-vocab" in out


def test_engine_cmd_forwards_kv_stream_mtp_and_draft_vocab(monkeypatch):
    def build_cmd(argv):
        args = serve.build_parser().parse_args(["model.scoria", "--lazy-load", *argv])
        monkeypatch.setattr(serve, "A", args)
        return serve.Engine().cmd

    cmd_default = build_cmd([])
    assert "--kv-stream" not in cmd_default and "--no-kv-stream" not in cmd_default
    assert "--mtp" not in cmd_default and "--draft-vocab" not in cmd_default

    cmd_on = build_cmd(["--kv-stream", "--mtp", "4", "--draft-vocab", "vocab.bin"])
    assert "--kv-stream" in cmd_on and "--no-kv-stream" not in cmd_on
    assert cmd_on[cmd_on.index("--mtp") + 1] == "4"
    assert cmd_on[cmd_on.index("--draft-vocab") + 1] == "vocab.bin"

    cmd_off = build_cmd(["--no-kv-stream"])
    assert "--no-kv-stream" in cmd_off and "--kv-stream" not in cmd_off


@pytest.mark.parametrize("profile,expected_ctx", [
    (None, 65536),
    ("iq5", 262144),
    ("q5-stream", 262144),
    ("q5k-max", 262144),
    ("desktop", 262144),
    ("ram32", 65536),
])
def test_profile_cli_parsing_default_ctx_and_forwarding(monkeypatch, profile, expected_ctx):
    argv = ["model.scoria", "--lazy-load"]
    if profile is not None:
        argv += ["--profile", profile]
    args = serve.build_parser().parse_args(argv)
    assert args.profile == profile
    assert args.ctx is None
    assert serve.default_ctx(args.profile) == expected_ctx

    args.ctx = serve.default_ctx(args.profile)
    monkeypatch.setattr(serve, "A", args)
    cmd = serve.Engine().cmd
    if profile is not None:
        assert cmd[cmd.index("--profile") + 1] == profile
    else:
        assert "--profile" not in cmd
    assert cmd[cmd.index("--ctx") + 1] == str(expected_ctx)





# ---- optional tokenizer imports (xgrammar) ----

def test_optional_tokenizer_imports_skipped(tmp_path):
    dmu = pytest.importorskip("transformers.dynamic_module_utils")
    f = tmp_path / "tok.py"
    f.write_text("import json\n\ndef g():\n    from xgrammar import TokenizerInfo\n    import surely_missing_pkg\n")
    orig = dmu.get_imports
    try:
        serve.allow_optional_tokenizer_imports()
        serve.allow_optional_tokenizer_imports()   # idempotent
        imps = dmu.get_imports(str(f))
        assert "xgrammar" not in imps and "surely_missing_pkg" in imps   # only the listed ones are dropped
    finally:
        dmu.get_imports = orig


def test_shipped_draft_vocab_goes_with_mtp(monkeypatch):
    def build_cmd(argv):
        monkeypatch.setattr(serve, "A", serve.build_parser().parse_args(["model.scoria", "--lazy-load", *argv]))
        return serve.Engine().cmd

    cmd = build_cmd(["--mtp", "3"])                      # MTP on: the shipped vocabulary (fits 24 GiB with iq5)
    dv = cmd[cmd.index("--draft-vocab") + 1]
    assert dv.endswith("qwen4-mtp.txt") and os.path.exists(dv)
    cmd = build_cmd(["--engine-args=--mtp 3"])          # MTP through --engine-args counts too
    assert "--draft-vocab" in cmd
    cmd = build_cmd(["--engine-args=--mtp 3 --draft-vocab mine.txt"])   # the user's own wins
    assert cmd.count("--draft-vocab") == 1 and "mine.txt" in cmd
    cmd = build_cmd(["--mtp", "3", "--draft-vocab", ""])                 # '' = the full head
    assert "--draft-vocab" not in cmd
    assert "--draft-vocab" not in build_cmd([])          # no MTP, no vocabulary


def test_web_loader(monkeypatch, tmp_path):
    first, second = [tmp_path / name for name in ("first.scoria", "second.scoria")]
    first.touch()
    second.touch()
    args = serve.build_parser().parse_args([str(first), "--lazy-load", "--ctx", "4096"])
    monkeypatch.setattr(serve, "A", args)
    engine = serve.Engine()
    monkeypatch.setattr(serve, "ENGINE", engine)
    assert engine.loader()["models"] == [first.name, second.name]

    starts = []

    def start():
        starts.append(engine.cmd)
        if engine.ctx == 32768:
            raise RuntimeError("out of memory")
        engine.p = object()

    monkeypatch.setattr(engine, "_start_locked", start)
    monkeypatch.setattr(engine, "_stop_locked", lambda reason: setattr(engine, "p", None))
    monkeypatch.setattr(engine, "is_loaded", lambda: engine.p is not None)

    def post(**changes):
        raw = json.dumps(dict({"model": 1, "ctx": 8192, "kv": 8}, **changes)).encode()
        sock = FakeSock()
        h = mk_handler(sock)
        h.path = "/v1/scoria/loader"
        h.headers = {"Content-Length": str(len(raw)), "X-Scoria-Loader": "1"}
        h.rfile = io.BytesIO(raw)
        h.do_POST()
        return int(sock.getvalue().split()[1])

    assert post(model=-1) == post(model="/tmp/a") == post(kv=4) == post(ctx=True) == 400
    with serve.REQUEST_LOCK:
        assert post() == 409
    assert not starts
    assert post() == 200
    assert engine.cmd[1:6] == [str(second), "--ctx", "8192", "--kv", "8"]
    assert post(model=0, ctx=32768) == 500
    assert starts[0] == starts[2]
    assert engine.loader()["loaded"] and engine.ctx == 8192 and args.pack == str(second)


def test_status_idle_s_zero_while_busy_and_loader_get_nonblocking(monkeypatch, tmp_path):
    first = tmp_path / "first.scoria"
    first.touch()
    args = serve.build_parser().parse_args([str(first), "--lazy-load", "--ctx", "4096"])
    monkeypatch.setattr(serve, "A", args)
    engine = serve.Engine()
    engine.p = object()
    monkeypatch.setattr(engine, "is_loaded", lambda: True)
    monkeypatch.setattr(serve, "ENGINE", engine)

    engine.last_used = serve.time.monotonic() - 42.0
    engine.set_phase("idle")
    assert engine.status()["idle_s"] >= 40.0
    for active in ("prefilling", "decoding", "vision", "draining", "loading"):
        engine.set_phase(active)
        assert engine.status()["idle_s"] == 0.0

    # GET /v1/scoria/loader must respond without blocking on ENGINE.lock
    with engine.lock:
        sock = FakeSock()
        h = mk_handler(sock)
        h.path = "/v1/scoria/loader"
        h.headers = {}
        h.do_GET()
        status_code = int(sock.getvalue().split()[1])
        assert status_code == 200


# ----------------------------------------------------------------------------------------------- --no-model & dynamic switching
def _write_fake_gguf(path, arch):
    """Write a minimal valid GGUF header containing only general.architecture."""
    import struct
    key = b"general.architecture"
    val = arch.encode("utf-8")
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
    kv = struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(val)) + val
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + kv)
    return path


def _http_call(method, path, body=None, headers=None):
    raw = json.dumps(body).encode() if body is not None else b""
    hdrs = dict(headers or {})
    if body is not None:
        hdrs.setdefault("Content-Length", str(len(raw)))
    sock = FakeSock()
    h = mk_handler(sock)
    h.command = method
    h.path = path
    h.headers = hdrs
    h.rfile = io.BytesIO(raw)
    if method == "GET":
        h.do_GET()
    else:
        h.do_POST()
    head, payload = sock.getvalue().split(b"\r\n\r\n", 1)
    code = int(head.split(b" ", 2)[1])
    return code, json.loads(payload)


def test_init_requires_pack_unless_no_model(monkeypatch):
    with pytest.raises(SystemExit):
        serve.init([])

    monkeypatch.setattr(serve, "WS", "/nonexistent-ws")
    monkeypatch.setattr(serve, "ROOT", "/nonexistent-root")
    serve.init(["--no-model", "--models-dir", "/nonexistent-models"])
    assert serve.A.pack is None
    assert serve.ENGINE.cmd is None
    assert serve.ENGINE.p is None
    assert serve.ENGINE.is_loaded() is False


def test_no_model_http_endpoints(monkeypatch, tmp_path):
    m_qwen = tmp_path / "qwen.scoria"
    m_qwen.touch()
    args = serve.build_parser().parse_args(["--no-model", "--models-dir", str(tmp_path)])
    monkeypatch.setattr(serve, "A", args)
    engine = serve.Engine()
    monkeypatch.setattr(serve, "ENGINE", engine)

    code, health = _http_call("GET", "/health")
    assert code == 200 and health["status"] == "ok" and health["loaded"] is False and health["phase"] == "unloaded"

    code, models = _http_call("GET", "/v1/models")
    assert code == 200 and models == {"object": "list", "data": []}

    code, loader = _http_call("GET", "/v1/scoria/loader")
    assert code == 200 and loader["loaded"] is False and loader["model"] == -1
    assert loader["models"] == ["qwen.scoria"]

    code, load_err = _http_call("POST", "/load")
    assert code == 400 and "No model selected" in load_err["error"]["message"]

    code, chat_err = _http_call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    assert code == 503 and "No model loaded" in chat_err["error"]["message"]

    code, cache = _http_call("GET", "/cache")
    assert code == 200 and cache["loaded"] is False and cache["entries"] == 0


def test_serve_xdg_defaults_and_model_discovery(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SCORIA_MODELS_DIR", raising=False)
    monkeypatch.delenv("SCORIA_LOG", raising=False)
    monkeypatch.delenv("SCORIA_CACHE_DIR", raising=False)

    xdg_models = tmp_path / "data" / "scoria" / "models"
    xdg_models.mkdir(parents=True)
    p_xdg = _write_fake_gguf(xdg_models / "Muse-Glimmer-Q4.gguf", "muse-glimmer")

    extra_dir = tmp_path / "extra-models"
    extra_dir.mkdir()
    p_cfg = extra_dir / "pack.scoria"
    p_cfg.touch()
    cfg_file = tmp_path / "cfg" / "scoria" / "config.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(json.dumps({"models_dirs": [str(extra_dir)], "cache_dir": str(tmp_path / "kv")}))

    args = serve.build_parser().parse_args(["--no-model"])
    assert args.log == str(tmp_path / "state" / "scoria" / "serve-log.jsonl")
    assert args.cache_dir == str(tmp_path / "kv")
    monkeypatch.setattr(serve, "A", args)
    monkeypatch.setattr(serve, "WS", "/nonexistent-ws")
    monkeypatch.setattr(serve, "ROOT", "/nonexistent-root")
    found = serve.web_models()
    assert str(p_cfg) in found and str(p_xdg) in found


def test_loader_includes_arches_and_scan_skips_pytest_dirs(monkeypatch, tmp_path):
    mdir = tmp_path / "models"
    p_nano = _write_fake_gguf(mdir / "nano.gguf", "nemochonk")
    p_glimmer = _write_fake_gguf(mdir / "glimmer.gguf", "muse-glimmer")
    _write_fake_gguf(mdir / "pytest-temp" / "fake.gguf", "qwen4exp")
    (mdir / "pytest-temp" / "fake.scoria").touch()

    args = serve.build_parser().parse_args(["--no-model", "--models-dir", str(mdir)])
    monkeypatch.setattr(serve, "A", args)
    engine = serve.Engine()
    ldr = engine.loader()
    assert "arches" in ldr
    assert dict(zip(ldr["models"], ldr["arches"])) == {"glimmer.gguf": "muse-glimmer", "nano.gguf": "nemochonk"}
    assert "fake.gguf" not in ldr["models"] and "fake.scoria" not in ldr["models"]
    assert p_nano.exists() and p_glimmer.exists()


def test_glimmer_missing_vision_lib_fallback_and_explicit_error(monkeypatch, tmp_path, capsys):
    pack = _write_fake_gguf(tmp_path / "Muse-Glimmer-Q4.gguf", "muse-glimmer")
    mmproj = _write_fake_gguf(tmp_path / "mmproj-Muse-Glimmer-f16.gguf", "clip")
    fake_bin = tmp_path / "scoria-serve"
    fake_bin.touch()

    class _DummyTok:
        eos_id = 1
        eot_id = 2
        default_gen = {}

        def __init__(self, path):
            self.path = path

    def _boom(lib, *a):
        raise FileNotFoundError(f"missing {lib}")

    monkeypatch.setitem(sys.modules, "gguf_tokenizer", types.SimpleNamespace(GgufTokenizer=_DummyTok))
    monkeypatch.setitem(sys.modules, "glimmer_vision", types.SimpleNamespace(GlimmerVision=_boom))

    # Auto-discovered projector with missing .so -> degrades gracefully to text-only
    args = serve.build_parser().parse_args([str(pack), "--engine-bin", str(fake_bin)])
    state = serve._load_runtime_state(str(pack), "muse-glimmer", args)
    assert state["arch"] == "muse-glimmer" and state["vision"] is None
    assert "Glimmer vision disabled" in capsys.readouterr().err

    # Explicit --mmproj with missing .so -> still raises
    args_exp = serve.build_parser().parse_args([str(pack), "--engine-bin", str(fake_bin), "--mmproj", str(mmproj)])
    with pytest.raises(FileNotFoundError):
        serve._load_runtime_state(str(pack), "muse-glimmer", args_exp)


def test_glimmer_5060m_prefers_native_cuda_lib_and_closes_old_vision(monkeypatch, tmp_path):
    pack = _write_fake_gguf(tmp_path / "Muse-Glimmer-Q4.gguf", "muse-glimmer")
    _write_fake_gguf(tmp_path / "mmproj-Muse-Glimmer-Q8_0.gguf", "clip")
    fake_bin = tmp_path / "scoria-serve"
    fake_bin.touch()
    cpu_lib = tmp_path / "libscoria_glimmer_vision.so"
    cuda_lib = tmp_path / "libscoria_glimmer_vision_5060m.so"
    cpu_lib.touch()

    class _DummyTok:
        eos_id = 1
        eot_id = 2
        default_gen = {}

        def __init__(self, path):
            self.path = path

    chosen = []

    class _DummyVis:
        def __init__(self, lib, *a):
            chosen.append(os.path.basename(lib))
            self.closed = 0

        def close(self):
            self.closed += 1

    monkeypatch.setitem(sys.modules, "gguf_tokenizer", types.SimpleNamespace(GgufTokenizer=_DummyTok))
    monkeypatch.setitem(sys.modules, "glimmer_vision", types.SimpleNamespace(GlimmerVision=_DummyVis))

    # Without CUDA lib, --vision-device 5060m falls back to libscoria_glimmer_vision.so
    args_5060 = serve.build_parser().parse_args([str(pack), "--engine-bin", str(fake_bin), "--vision-device", "5060m"])
    st_fb = serve._load_runtime_state(str(pack), "muse-glimmer", args_5060)
    assert chosen[-1] == "libscoria_glimmer_vision.so"

    # With CUDA lib present, --vision-device 5060m prefers libscoria_glimmer_vision_5060m.so
    cuda_lib.touch()
    st_cu = serve._load_runtime_state(str(pack), "muse-glimmer", args_5060)
    assert chosen[-1] == "libscoria_glimmer_vision_5060m.so"

    # CPU mode still picks libscoria_glimmer_vision.so
    args_cpu = serve.build_parser().parse_args([str(pack), "--engine-bin", str(fake_bin), "--vision-device", "cpu"])
    serve._load_runtime_state(str(pack), "muse-glimmer", args_cpu)
    assert chosen[-1] == "libscoria_glimmer_vision.so"

    # _apply_runtime_state closes previous vision encoder when replacing it
    monkeypatch.setattr(serve, "A", args_5060)
    monkeypatch.setattr(serve, "VISION", st_fb["vision"])
    serve._apply_runtime_state(st_cu)
    assert st_fb["vision"].closed == 1
    assert st_cu["vision"].closed == 0


def test_web_models_discovery_filters_shards_helpers_depth_symlinks_and_arches(monkeypatch, tmp_path):
    mdir = tmp_path / "models"
    mdir.mkdir()
    p_scoria = mdir / "pack.scoria"
    p_scoria.touch()
    p_glimmer = _write_fake_gguf(mdir / "glimmer" / "Muse-Glimmer-Q4.gguf", "muse-glimmer")
    p_nano_1 = _write_fake_gguf(mdir / "a" / "b" / "NemoChonk-00001-of-00002.gguf", "nemochonk")
    _write_fake_gguf(mdir / "a" / "b" / "NemoChonk-00002-of-00002.gguf", "nemochonk")  # secondary shard
    _write_fake_gguf(mdir / "mmproj-Muse-Glimmer-f16.gguf", "clip")
    _write_fake_gguf(mdir / "dflash-Muse-Glimmer.gguf", "muse-glimmer")
    _write_fake_gguf(mdir / "llama.gguf", "llama")  # unsupported arch
    _write_fake_gguf(mdir / "d1" / "d2" / "d3" / "qwen-depth3.gguf", "qwen4exp")
    _write_fake_gguf(mdir / "d1" / "d2" / "d3" / "d4" / "too-deep.gguf", "qwen4exp")
    sym = mdir / "linked.scoria"
    sym.symlink_to(p_scoria)

    extra = _write_fake_gguf(tmp_path / "extra" / "extra-glimmer.gguf", "muse-glimmer")

    args = serve.build_parser().parse_args([
        "--no-model", "--models-dir", str(mdir), "--models-dir", str(mdir), "--web-model", str(extra),
    ])
    monkeypatch.setattr(serve, "A", args)
    found = [os.path.basename(p) for p in serve.web_models()]
    assert "extra-glimmer.gguf" in found
    assert "pack.scoria" in found
    assert "Muse-Glimmer-Q4.gguf" in found
    assert "NemoChonk-00001-of-00002.gguf" in found
    assert "qwen-depth3.gguf" in found
    assert "NemoChonk-00002-of-00002.gguf" not in found
    assert "mmproj-Muse-Glimmer-f16.gguf" not in found
    assert "dflash-Muse-Glimmer.gguf" not in found
    assert "llama.gguf" not in found
    assert "too-deep.gguf" not in found
    assert "linked.scoria" not in found
    assert len(found) == len(set(found))
    assert p_glimmer.exists() and p_nano_1.exists()

    # Default discovery with --no-model and no --models-dir uses deduplicated WS, ROOT, cwd
    monkeypatch.setattr(serve, "WS", str(mdir))
    monkeypatch.setattr(serve, "ROOT", str(mdir))
    monkeypatch.chdir(mdir)
    monkeypatch.setattr(serve, "A", serve.build_parser().parse_args(["--no-model"]))
    default_found = [os.path.basename(p) for p in serve.web_models()]
    assert "pack.scoria" in default_found and "Muse-Glimmer-Q4.gguf" in default_found
    assert len(default_found) == len(set(default_found))


def test_dynamic_arch_switching_and_custom_path(monkeypatch, tmp_path):
    mdir = tmp_path / "models"
    p_nano = _write_fake_gguf(mdir / "nano.gguf", "nemochonk")
    p_glimmer = _write_fake_gguf(mdir / "glimmer.gguf", "muse-glimmer")
    p_qwen = tmp_path / "custom" / "qwen.scoria"
    p_qwen.parent.mkdir(parents=True)
    p_qwen.touch()

    class _DummyTok:
        def __init__(self, path):
            self.path = path
            self.default_gen = {"temperature": 0.6}
            self.eos_id = 1
            self.eot_id = 2

        def tokenize_segment(self, text, allow_special=False):
            return [42]

    monkeypatch.setitem(sys.modules, "gguf_tokenizer", types.SimpleNamespace(
        peek_gguf_arch=lambda p: {"nano.gguf": "nemochonk", "glimmer.gguf": "muse-glimmer"}.get(os.path.basename(p), ""),
        GgufTokenizer=_DummyTok,
    ))
    monkeypatch.setattr(serve, "_load_runtime_state", lambda pack, arch, args: {
        "arch": arch,
        "tok": _DummyTok(pack),
        "q": None,
        "gen": {"arch": arch},
        "stops": [10, 11] if arch == "nemochonk" else [20, 21],
        "think_o": 34 if arch == "nemochonk" else (-1 if arch == "muse-glimmer" else 99),
        "think_c": 35 if arch == "nemochonk" else (-1 if arch == "muse-glimmer" else 100),
        "tool_o": -1 if arch != "qwen4exp" else 101,
        "think_budget_ids": [],
        "tool_call_o": "<tool_call>",
        "tool_call_c": "</tool_call>",
        "model_id": serve.DEFAULT_MODEL_IDS[arch],
        "vision": None,
        "vision_lib": "",
        "vision_swap": 0,
    })

    # Start with --no-model and incompatible Qwen flags set
    args = serve.build_parser().parse_args([
        "--no-model", "--models-dir", str(mdir), "--profile", "iq5", "--mtp", "3",
        "--dflash", "/tmp/dflash.gguf", "--kv-stream", "--vision", "--no-vision",
    ])
    monkeypatch.setattr(serve, "A", args)
    monkeypatch.setattr(serve, "MODEL_ARCH", "qwen4exp")
    monkeypatch.setattr(serve, "TOK", None)
    monkeypatch.setattr(serve, "Q", None)
    monkeypatch.setattr(serve, "GEN", {})
    monkeypatch.setattr(serve, "STOPS", [serve.IM_END, serve.EOT])
    monkeypatch.setattr(serve, "THINK_O", None)
    monkeypatch.setattr(serve, "THINK_C", None)
    monkeypatch.setattr(serve, "TOOL_O", None)
    monkeypatch.setattr(serve, "VISION", None)
    monkeypatch.setattr(serve, "VISION_LIB", "")
    monkeypatch.setattr(serve, "VISION_SWAP", 0)
    monkeypatch.setattr(serve, "THINK_BUDGET_IDS", [])
    monkeypatch.setattr(serve, "TOOL_CALL_O", "<tool_call>")
    monkeypatch.setattr(serve, "TOOL_CALL_C", "</tool_call>")

    engine = serve.Engine()
    monkeypatch.setattr(serve, "ENGINE", engine)

    fail_next = {"flag": False}

    def fake_start():
        if fail_next["flag"] and engine.cmd[1] == str(p_qwen):
            raise RuntimeError("boom")
        engine.p = object()

    monkeypatch.setattr(engine, "_start_locked", fake_start)
    monkeypatch.setattr(engine, "_stop_locked", lambda reason: setattr(engine, "p", None))
    monkeypatch.setattr(engine, "is_loaded", lambda: engine.p is not None)

    hdr = {"X-Scoria-Loader": "1"}
    names = engine.loader()["models"]
    nano_idx = names.index("nano.gguf")
    glimmer_idx = names.index("glimmer.gguf")

    # NemoChonk enforces ctx <= 524288 and kv == 0
    assert _http_call("POST", "/v1/scoria/loader", {"model": nano_idx, "ctx": 524289, "kv": 0}, hdr)[0] == 400
    assert _http_call("POST", "/v1/scoria/loader", {"model": nano_idx, "ctx": 2048, "kv": 8}, hdr)[0] == 400

    # Valid load into NemoChonk clears incompatible flags
    code, res = _http_call("POST", "/v1/scoria/loader", {"model": nano_idx, "ctx": 524288, "kv": 0, "nano_lookup": True}, hdr)
    assert code == 200 and res["loaded"] is True and res["arch"] == "nemochonk"
    assert res["nano_lookup"] and "--nano-lookup" in engine.cmd and res["ctx"] == 524288
    assert serve.MODEL_ARCH == "nemochonk" and serve.A.model_id == "nemochonk-nano-95b-a7b"
    assert serve.THINK_O == 34 and serve.THINK_C == 35 and serve.STOPS == [10, 11]
    assert "--profile" not in engine.cmd and "--mtp" not in engine.cmd and "--dflash" not in engine.cmd and "--kv-stream" not in engine.cmd

    # Switch to Muse Glimmer with one matching helper.
    draft = _write_fake_gguf(mdir / "dflash-Muse-Glimmer-1.5-30B-Q4.gguf", "dflash")
    assert engine.loader()["drafters"][glimmer_idx] == [draft.name]
    code, res = _http_call("POST", "/v1/scoria/loader", {"model": glimmer_idx, "ctx": 16384, "kv": 8}, hdr)
    assert code == 200 and res["arch"] == "muse-glimmer"
    assert serve.MODEL_ARCH == "muse-glimmer" and serve.A.model_id == "muse-glimmer-1.5-30b"
    assert serve.THINK_O == -1 and serve.STOPS == [20, 21]

    assert "--nano-lookup" not in engine.cmd
    assert res["drafter"] == draft.name
    assert engine.cmd[engine.cmd.index("--dflash") + 1] == str(draft)
    cfg = {"model": glimmer_idx, "ctx": 16384, "kv": 8}
    engine.configure(dict(cfg, draft_mode="off"))
    assert "--dflash" not in engine.cmd
    other = _write_fake_gguf(mdir / "dflash-Muse-Glimmer-1.5-30B-Q8.gguf", "dflash")
    with pytest.raises(ValueError, match="Multiple DFlash"):
        engine.configure(cfg)
    with pytest.raises(ValueError, match="unavailable"):
        engine.configure(dict(cfg, draft_mode="../other.gguf"))
    assert engine.configure(dict(cfg, draft_mode=other.name))["drafter"] == other.name

    # Invalid custom path rejected cleanly
    assert _http_call("POST", "/v1/scoria/loader", {"path": str(tmp_path / "missing.gguf"), "ctx": 4096, "kv": 0}, hdr)[0] == 400
    not_model = tmp_path / "notes.txt"
    not_model.write_text("hi")
    assert _http_call("POST", "/v1/scoria/loader", {"path": str(not_model), "ctx": 4096, "kv": 0}, hdr)[0] == 400

    # Failure during start rolls back without clobbering current arch/globals
    fail_next["flag"] = True
    assert _http_call("POST", "/v1/scoria/loader", {"path": str(p_qwen), "ctx": 8192, "kv": 0}, hdr)[0] == 500
    assert serve.MODEL_ARCH == "muse-glimmer" and serve.A.pack == str(p_glimmer)
    assert engine.is_loaded() is True

    # Load custom path (Qwen4 .scoria) succeeds and registers in loader list
    fail_next["flag"] = False
    code, res = _http_call("POST", "/v1/scoria/loader", {"path": str(p_qwen), "ctx": 8192, "kv": 0}, hdr)
    assert code == 200 and res["arch"] == "qwen4exp" and res["pack"] == str(p_qwen)
    assert "qwen.scoria" in res["models"] and res["model"] == res["models"].index("qwen.scoria")
    assert serve.MODEL_ARCH == "qwen4exp" and serve.A.model_id == "scoria-qwen4-35b-a3b"
    assert p_nano.exists()


@pytest.mark.parametrize("oom", [False, True])
def test_vision_batch_budget_order_and_duplicates(monkeypatch, oom):
    np = pytest.importorskip("numpy")
    calls = []

    class Encoder:
        def encode_images(self, images):
            calls.append([img.width for img in images])
            if oom and len(images) > 1:
                raise RuntimeError("out of memory")
            grids = [(1, 2, img.width // 128) for img in images]
            return np.concatenate([np.full((img.width // 256, 2), img.width) for img in images]), grids

        def trim_scratch(self):
            pass

    monkeypatch.setitem(sys.modules, "vision_5060m", types.SimpleNamespace(smart_resize=lambda h, w: (h, w)))
    monkeypatch.setattr(serve, "VISION", Encoder())
    monkeypatch.setattr(serve, "_VIS_EMB_CACHE", {})
    monkeypatch.setattr(serve, "load_pil_image", lambda u: types.SimpleNamespace(height=1024, width=int(u)))
    urls = ["256", "512", "256", "1024"]
    for _ in range(2):
        rows, grids = serve.encode_images_cached(urls)
        assert rows[:, 0].tolist() == [256, 512, 512, 256, 1024, 1024, 1024, 1024]
        assert [g[2] for g in grids] == [2, 4, 2, 8]
    assert calls == [[256, 512]] + ([[256], [512]] if oom else []) + [[1024]]


def test_vision_swap_resumes_after_init_failure(monkeypatch):
    pytest.importorskip("numpy")
    import threading
    events = []
    engine = types.SimpleNamespace(lock=threading.Lock(),
                                   suspend_5060m=lambda n: events.append(("suspend", n)),
                                   resume_5060m=lambda: events.append("resume"))

    def fail(*args, **kwargs):
        raise RuntimeError("vision init failed")

    monkeypatch.setattr(serve, "_VIS_EMB_CACHE", {})
    monkeypatch.setattr(serve, "ENGINE", engine)
    monkeypatch.setattr(serve, "VISION", None)
    monkeypatch.setattr(serve, "VISION_SWAP", 3)
    monkeypatch.setattr(serve, "VisionEncoder5060M", fail)
    with pytest.raises(RuntimeError, match="vision init failed"):
        serve.encode_images_cached(["unused"])
    assert events == [("suspend", 3), "resume"]


def test_keepalive_during_prefill():
    import threading
    sent = threading.Event()

    class Sink(FakeSock):
        def write(self, data):
            n = super().write(data)
            sent.set()
            return n

    sock = Sink()
    h = mk_handler(sock)
    with h._keepalive(True, interval=0.01):
        assert sent.wait(1)
    frame = serve.http_chunk(b": keepalive\n\n")
    assert sock.getvalue().replace(frame, b"") == b""
    assert h._write_lock is None


def test_igpu_library_selection(monkeypatch, tmp_path):
    pack = _write_fake_gguf(tmp_path / "Muse-Glimmer-Q4.gguf", "muse-glimmer")
    _write_fake_gguf(tmp_path / "mmproj-Muse-Glimmer-Q8_0.gguf", "clip")
    args = serve.build_parser().parse_args([str(pack), "--engine-bin", str(tmp_path / "scoria-serve"),
                                             "--vision-device", "igpu"])
    tok = types.SimpleNamespace(eos_id=1, eot_id=2, default_gen={})
    monkeypatch.setitem(sys.modules, "gguf_tokenizer", types.SimpleNamespace(GgufTokenizer=lambda p: tok))
    monkeypatch.setitem(sys.modules, "glimmer_vision", types.SimpleNamespace(GlimmerVision=lambda lib, *a: lib))
    with pytest.raises(ValueError, match="SCORIA_VULKAN_VISION"):
        serve._load_runtime_state(str(pack), "muse-glimmer", args)
    lib = tmp_path / "libscoria_glimmer_vision_igpu.so"
    lib.touch()
    assert serve._load_runtime_state(str(pack), "muse-glimmer", args)["vision"] == lib

    monkeypatch.setitem(sys.modules, "vision_5060m", types.SimpleNamespace(
        VisionEncoder5060M=None, VisionEncoderCPU=None, compute_mrope_3d=None))
    monkeypatch.setitem(sys.modules, "igpu_vision", types.SimpleNamespace(qwen_encoder=lambda m, p, l: l))
    lib = tmp_path / "libscoria_igpu_vision.so"
    lib.touch()
    assert serve._init_qwen_vision("qwen.scoria", args) == (lib, str(lib), 0)
