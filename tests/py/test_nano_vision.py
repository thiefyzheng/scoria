"""Unit tests for Nano vision frontend (tools/nano_vision.py and tools/serve.py)."""
import ctypes
import hashlib
import os
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import nano_vision
import serve


def _write_minimal_gguf(path: Path, arch="nemochonk"):
    def _s(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, 1))
        f.write(_s("general.architecture") + struct.pack("<I", 8) + _s(arch))


def test_expand_single_and_multi():
    assert nano_vision.expand([1, 10, 4], [3], 10, 13) == [1, -1, -2, -3, 13, 4]
    assert nano_vision.expand([1, 10, 99, 10, 4], [2, 3], 10, 13) == [
        1, -1, -2, 13, 99, -3, -4, -5, 13, 4
    ]
    with pytest.raises(ValueError, match="placeholders"):
        nano_vision.expand([1, 10, 4], [2, 3], 10, 13)


def test_nano_vision_cache_and_prepare(monkeypatch, tmp_path):
    calls = []
    width = 16
    emb_rows = np.arange(3 * width, dtype=np.float32).reshape(3, width) * 0.1

    class FakeLib:
        def __init__(self, _path):
            self.nano_vision_error = SimpleNamespace(restype=None)
            self.nano_vision_free = SimpleNamespace(argtypes=None, restype=None)
            self.nano_vision_init = SimpleNamespace(argtypes=None, restype=None)
            self.nano_vision_encode = SimpleNamespace(argtypes=None, restype=None)
            self.nano_vision_trim_scratch = SimpleNamespace(argtypes=None, restype=None)
            self._buf = emb_rows.copy()
            # Wrap callables
            self.nano_vision_error = lambda: b"fake err"
            self.nano_vision_free = lambda ctx: None
            self.nano_vision_trim_scratch = lambda ctx: None

            def init_fn(_target, _proj, gpu, w_out):
                calls.append(("init", bool(gpu)))
                w_out._obj.value = width
                return 0x1234

            def enc_fn(_ctx, w, h, _ptr, n_out):
                calls.append(("encode", w, h))
                n_out._obj.value = len(self._buf)
                return self._buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            self.nano_vision_init = init_fn
            self.nano_vision_encode = enc_fn

    monkeypatch.setattr(nano_vision.C, "CDLL", FakeLib)
    proj = tmp_path / "mmproj-BF16.gguf"
    proj.write_bytes(b"GGUF")
    tok = SimpleNamespace(_vocab={"[IMG]": 10, "[IMG_END]": 13})

    vis = nano_vision.NanoVision("fake.so", "model.gguf", proj, "cpu", tok)
    vis.disk_cache_dir = str(tmp_path / "diskcache")
    assert vis.width == width
    assert calls == [("init", False)]

    img = Image.new("RGB", (28, 28), color=(10, 20, 30))
    # First encode hits native lib
    r1 = vis.encode(img)
    assert r1.shape == (3, width)
    assert len(calls) == 2

    # Second encode hits RAM cache
    r2 = vis.encode(img)
    assert np.array_equal(r1, r2)
    assert len(calls) == 2

    # Drop RAM cache -> disk cache hit
    vis.cache.clear()
    vis.hash_cache.clear()
    r3 = vis.encode(img)
    assert np.array_equal(r1, r3)
    assert len(calls) == 2

    # URL cache hit
    loads = []

    def loader(u):
        loads.append(u)
        return img

    expanded, (shm_path, meta) = vis.prepare_urls([1, 10, 4], ["mem://a"], loader, ctx=64)
    try:
        assert expanded == [1, -1, -2, -3, 13, 4]
        assert meta == f"3:{hashlib.sha256(r1).hexdigest()}"
        assert os.path.getsize(shm_path) == r1.nbytes
    finally:
        os.unlink(shm_path)

    # Second prepare_urls reuses URL cache without invoking loader
    _, (shm_path2, _) = vis.prepare_urls([1, 10, 4], ["mem://a"], loader, ctx=64)
    os.unlink(shm_path2)
    assert len(loads) == 1

    # Context overflow raises and cleans up shm file
    with pytest.raises(ValueError, match="context window"):
        vis.prepare([1, 10, 4], [img], ctx=5)
    vis.close()


def test_find_nano_mmproj(tmp_path):
    sub = tmp_path / "UD-Q4_K_XL"
    sub.mkdir()
    model = sub / "NemoChonk-Nano-00001-of-00002.gguf"
    model.write_bytes(b"")

    assert serve._find_nano_mmproj(model, None) is None

    # Parent directory discovery (Unsloth layout)
    p_mm = tmp_path / "mmproj-BF16.gguf"
    p_mm.write_bytes(b"")
    assert serve._find_nano_mmproj(model, None) == p_mm

    # Sibling takes precedence over parent
    s_mm = sub / "mmproj-F16.gguf"
    s_mm.write_bytes(b"")
    assert serve._find_nano_mmproj(model, None) == s_mm

    # Multiple matches raise
    s_mm2 = sub / "mmproj-BF16.gguf"
    s_mm2.write_bytes(b"")
    with pytest.raises(ValueError, match="multiple Nano projectors"):
        serve._find_nano_mmproj(model, None)

    # Explicit overrides
    assert serve._find_nano_mmproj(model, str(p_mm)) == p_mm


def test_serve_nano_vision_routing_and_queue(monkeypatch, tmp_path):
    # Reject xtx for Nano
    proj = tmp_path / "mmproj-BF16.gguf"
    proj.write_bytes(b"GGUF")
    pack = tmp_path / "nano.gguf"
    _write_minimal_gguf(pack, "nemochonk")

    fake_tok = SimpleNamespace(
        eos_id=2, eot_id=2, default_gen={"temperature": 0.0, "top_p": 1.0, "top_k": 0},
        _vocab={"[TOOL_CALLS]": 9, "[IMG]": 10, "[IMG_END]": 13},
        apply_chat_template=lambda msgs, **kw: {"input_ids": [1, 3, 10, 99, 4]},
    )
    import gguf_tokenizer
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", lambda _p: fake_tok)

    args = serve.build_parser().parse_args([str(pack), "--vision-device", "xtx", "--mmproj", str(proj)])
    with pytest.raises(ValueError, match="not xtx"):
        serve._load_runtime_state(str(pack), "nemochonk", args)

    # Missing library without explicit --mmproj degrades gracefully
    args_auto = serve.build_parser().parse_args([str(pack), "--engine-bin", str(tmp_path / "scoria-serve")])
    rt = serve._load_runtime_state(str(pack), "nemochonk", args_auto)
    assert rt["vision"] is None

    args_auto.vision_device = "igpu"
    with pytest.raises(ValueError, match="SCORIA_VULKAN_VISION"):
        serve._load_runtime_state(str(pack), "nemochonk", args_auto)
    lib = tmp_path / "libscoria_nano_vision_igpu.so"
    lib.touch()
    import nano_vision
    monkeypatch.setattr(nano_vision, "NanoVision", lambda library, target, proj, device, tok: (library, device))
    rt = serve._load_runtime_state(str(pack), "nemochonk", args_auto)
    assert rt["vision"] == (lib, "igpu")

    # With fake vision enabled, _render_chat accepts images and NANO_QUEUE skips prefix checkpointing
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "TOK", fake_tok)
    monkeypatch.setattr(serve, "VISION", object())
    monkeypatch.setattr(serve, "A", SimpleNamespace(effort="high"))
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]}]}
    msgs, images, tools, stop, effort, prompt = serve._render_chat(body)
    assert len(images) == 1
    assert prompt == [1, 3, 10, 99, 4]

    q = serve.NanoPrefillQueue()
    item1 = {"body": body}
    item2 = {"body": body}
    q.plan([item1, item2])
    assert "prefix" not in item1 and "prefix" not in item2

    # Without vision, image requests raise
    monkeypatch.setattr(serve, "VISION", None)
    with pytest.raises(ValueError, match="requires an image URL and an enabled --mmproj"):
        serve._render_chat(body)
