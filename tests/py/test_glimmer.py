"""Glimmer stream parsing tests, independent of weights and HIP."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import serve


class Tokenizer:
    start_id, message_id, eom_id = 1, 2, 3

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(map(chr, tokens))


def test_glimmer_header_call():
    tools = [{"function": {"name": "read", "parameters": {"properties": {
        "path": {"type": "string"}, "limit": {"type": "number"}}}}}]
    stream = serve.GlimmerStream(tok=Tokenizer(), stops=[4], tools=tools)
    body = '<atem:parameter name="path">123</atem:parameter>\n<atem:parameter name="limit">1.0</atem:parameter>'
    stream.feed([1, *map(ord, "assistant to=read"), 2, *map(ord, body)])
    [(kind, call)] = stream.feed([4])
    assert kind == "tool_call" and call["function"]["name"] == "read"
    assert json.loads(call["function"]["arguments"]) == {"path": "123", "limit": 1}
    assert not stream.finish()


def test_glimmer_explicit_call_and_text():
    stream = serve.GlimmerStream(tok=Tokenizer(), stops=[4])
    body = '<atem:invoke name="list"></atem:invoke>'
    events = stream.feed([1, *map(ord, "to=user"), 2, ord("A"), 3,
                          1, *map(ord, "to=tools"), 2, *map(ord, body), 3])
    assert events[0] == ("content", "A")
    assert events[1][1]["function"]["name"] == "list"
    assert not stream.finish()


def test_glimmer_gpu_rewind():
    """Opt in with GLIMMER_MODEL and GLIMMER_DRAFT pointing to local GGUFs."""
    import os
    import subprocess
    import pytest
    if not (os.getenv("GLIMMER_MODEL") and os.getenv("GLIMMER_DRAFT")):
        pytest.skip("needs Glimmer and DFlash GGUFs and a ROCm GPU")
    root = Path(__file__).resolve().parents[2]
    cmd = [root / "build/scoria-serve", os.environ["GLIMMER_MODEL"], "--ctx", "8192",
           "--dflash", os.environ["GLIMMER_DRAFT"]]
    prompt = list(range(100, 7100))
    branch = prompt[:-20] + [120, 45, 99]
    requests = [prompt, branch, branch, prompt[:512], branch]
    data = "".join(f"G 24 0 1 64 42 0 {len(x)} " + " ".join(map(str, x)) + "\n" for x in requests)
    # Closing stdin mid-request signals cancellation. Keep it open until
    # the last completion, just like the HTTP frontend.
    lines = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for request in data.splitlines():
            print(request, file=proc.stdin, flush=True)
            for line in proc.stdout:
                lines.append(line)
                if line.startswith(("D ", "E ")):
                    break
            else:
                pytest.fail("worker exited early")
        proc.stdin.close()
        assert proc.wait(timeout=15) == 0
    reuse, generated = [], []
    for line in lines:
        if line.startswith("R "):
            reuse.append(int(line.split()[1]))
            generated.append([])
        elif line.startswith("T "):
            generated[-1].extend(map(int, line.split()[1:]))
        elif line.startswith("E "):
            pytest.fail(line)
    assert reuse == [0, 6980, len(branch) - 1, 0, 512]
    assert all(len(x) == 24 for x in generated)
    assert generated[1] == generated[2] == generated[4]
