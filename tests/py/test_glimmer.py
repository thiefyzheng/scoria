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


def test_glimmer_inkling2(tmp_path):
    """Inkling2 isolates digit triples and accepts whole vocabulary pieces before BPE."""
    import struct
    import pytest
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    from gguf_tokenizer import GgufTokenizer

    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    words = ["1", "2", "3", "4", "123", "1234", "Ċ", "ĊĊ", "atem", "a", "t", "e", "m"]
    path = tmp_path / "test.gguf"
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
        + string("tokenizer.ggml.pre") + struct.pack("<I", 8) + string("inkling2")
        + string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(words))
        + b"".join(map(string, words))
    )
    tok = GgufTokenizer(path)
    assert tok.encode("1234\n\natem", add_special_tokens=False) == [4, 3, 7, 8]


def test_glimmer_tool_token_ids():
    """Token IDs from llama.cpp's vocabulary-only tokenizer for Muse Glimmer 1.5."""
    import os
    import pytest
    if not os.getenv("GLIMMER_MODEL"):
        pytest.skip("set GLIMMER_MODEL to the target GGUF")
    from gguf_tokenizer import GgufTokenizer

    tok = GgufTokenizer(os.environ["GLIMMER_MODEL"])
    body = ('<atem:function_calls>\n<atem:invoke name="bash">\n'
            '<atem:parameter name="command">echo hello</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>')
    ids = tok.encode('<|start|>assistant to=bash<|message|>' + body + '<|eot|>')
    assert ids == [
        200000, 200022, 140680, 328, 41, 26652, 200023, 40, 33255, 50337, 123688,
        460, 40, 33255, 38, 68137, 1327, 508, 26652, 1153, 40, 33255, 38, 16691,
        1327, 508, 9830, 1110, 7583, 47244, 695, 33255, 38, 16691, 460, 695,
        33255, 38, 68137, 460, 695, 33255, 50337, 123688, 42, 200008,
    ]
    stream = serve.GlimmerStream(tok=tok, stops=[tok.eot_id], tools=[{"name": "bash"}])
    events = [event for token in ids[1:] for event in stream.feed([token])] + stream.finish()
    [(kind, call)] = events
    assert kind == "tool_call" and call["function"]["name"] == "bash"
    assert json.loads(call["function"]["arguments"]) == {"command": "echo hello"}


def test_glimmer_image_rows():
    from glimmer_vision import expand
    import pytest
    assert serve.build_parser().parse_args(["model"]).vision_device == "cpu"
    tokens = (8, 9, 10)
    assert expand([1, 9, 2, 9], [2, 3], tokens) == [1, 8, -1, -2, 10, 2, 8, -3, -4, -5, 10]
    with pytest.raises(ValueError):
        expand([1, 9, 9], [1], tokens)


def test_glimmer_image_identity_and_cleanup(monkeypatch, tmp_path):
    import glimmer_vision as gv
    import pytest
    np = pytest.importorskip("numpy")
    v = gv.GlimmerVision.__new__(gv.GlimmerVision)
    v.tokens = (8, 9, 10)
    v.encode = lambda value: np.full((2, 4), value, dtype=np.float32)
    create = gv.tempfile.NamedTemporaryFile
    monkeypatch.setattr(gv.tempfile, "NamedTemporaryFile",
                        lambda **opts: create(**{**opts, "dir": tmp_path}))
    def prepare(values, prompt=None):
        prompt = [9] * len(values) if prompt is None else prompt
        expanded, (name, key) = v.prepare(prompt, values, 100)
        raw = b"".join(v.encode(x).tobytes() for x in values)
        assert Path(name).read_bytes() == raw
        Path(name).unlink()
        return expanded, key
    exp1, key1 = prepare([1])
    assert exp1 == [8, -1, -2, 10]
    assert key1.startswith("2:") and key1 == prepare([1])[1] != prepare([2])[1]
    exp2, key2 = prepare([1, 2], [9, 1, 9])
    assert exp2 == [8, -1, -2, 10, 1, 8, -3, -4, 10]
    assert key2.split(",")[0] == key1
    assert key2.split(",")[1] == prepare([2])[1]
    assert prepare([3, 2], [9, 1, 9])[1].split(",")[0] != key1
    with pytest.raises(ValueError):
        v.prepare([9], [1], 4)
    assert not list(tmp_path.iterdir())


def test_glimmer_vision_url_and_disk_cache(monkeypatch, tmp_path):
    import threading
    from collections import OrderedDict
    import glimmer_vision as gv
    import pytest
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")

    disk_dir = tmp_path / "disk"
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    create = gv.tempfile.NamedTemporaryFile
    monkeypatch.setattr(gv.tempfile, "NamedTemporaryFile",
                        lambda **opts: create(**{**opts, "dir": shm_dir}))

    v = gv.GlimmerVision.__new__(gv.GlimmerVision)
    v.tokens = (8, 9, 10)
    v.width = 4
    v.lock = threading.Lock()
    v.cache = OrderedDict()
    v.hash_cache = {}
    v.url_cache = {}
    v.disk_index = {}
    v.ram_cache_bytes = 16  # tiny: forces spill to disk cache for 2x4 float32 (32 bytes)
    v.disk_cache_bytes = 1024 * 1024
    v.disk_cache_dir = str(disk_dir)
    v.proj_tag = "testproj"

    encode_calls = []

    def make_fake_encode(inst):
        def fake_encode_rgb(key, w, h, rgb):
            if key in inst.cache:
                inst.cache.move_to_end(key)
                return inst.cache[key], inst.hash_cache[key]
            hit = inst._load_disk_locked(key)
            if hit is not None:
                return hit
            encode_calls.append(key)
            rows = np.full((2, 4), float(rgb[0, 0, 0]), dtype=np.float32)
            import hashlib
            rh = hashlib.sha256(rows).hexdigest()
            inst._save_disk_locked(key, rows, rh)
            inst._store_ram_locked(key, rows, rh)
            return rows, rh
        return fake_encode_rgb

    v._encode_rgb_locked = make_fake_encode(v)

    load_calls = []

    def loader(url):
        load_calls.append(url)
        val = 1 if url == "u1" else 2
        return Image.fromarray(np.full((4, 4, 3), val, dtype=np.uint8))

    progress = []
    exp1, (name1, key1) = v.prepare_urls([9, 9], ["u1", "u2"], loader, 100,
                                          on_progress=lambda d, t: progress.append((d, t)))
    Path(name1).unlink()
    assert exp1 == [8, -1, -2, 10, 8, -3, -4, 10]
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert len(load_calls) == 2 and len(encode_calls) == 2

    # Second call hits url_cache + disk cache: zero reloads, zero re-encodes!
    exp2, (name2, key2) = v.prepare_urls([9, 9], ["u1", "u2"], loader, 100)
    Path(name2).unlink()
    assert exp2 == exp1 and key2 == key1
    assert len(load_calls) == 2 and len(encode_calls) == 2

    # New instance with empty url_cache/RAM cache still hits disk cache after loader
    v2 = gv.GlimmerVision.__new__(gv.GlimmerVision)
    v2.tokens, v2.width = v.tokens, v.width
    v2.lock, v2.cache, v2.hash_cache, v2.url_cache, v2.disk_index = threading.Lock(), OrderedDict(), {}, {}, {}
    v2.ram_cache_bytes, v2.disk_cache_bytes, v2.disk_cache_dir, v2.proj_tag = 4096, v.disk_cache_bytes, str(disk_dir), "testproj"
    v2._encode_rgb_locked = make_fake_encode(v2)
    _, (name3, key3) = v2.prepare_urls([9], ["u1"], loader, 100)
    Path(name3).unlink()
    assert key3 == key1.split(",")[0]
    assert len(load_calls) == 3 and len(encode_calls) == 2


def test_glimmer_vision_close_idempotent():
    import threading
    import weakref
    import glimmer_vision as gv

    freed = []

    class _FakeLib:
        def glimmer_vision_free(self, ctx):
            freed.append(ctx)

    v = gv.GlimmerVision.__new__(gv.GlimmerVision)
    v.lib = _FakeLib()
    v.ctx = object()
    v.lock = threading.Lock()
    v._finalizer = weakref.finalize(v, v.lib.glimmer_vision_free, v.ctx)
    ctx_ref = v.ctx

    v.close()
    v.close()
    assert freed == [ctx_ref]
    assert v.ctx is None
    assert not v._finalizer if v._finalizer is None else False
