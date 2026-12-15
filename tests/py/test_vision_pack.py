"""tools/vision_5060m.read_pack_visual: the vision tower read from a .scoria pack (no checkpoint shards)."""

import json
import os
import struct
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
v = pytest.importorskip("vision_5060m")


def write_pack(path, tensors, config):
    blobs, entries, off = [], [], 0
    for name, (enc, x) in tensors.items():
        b = (x.view(torch.int16) if enc == "bf16" else x).numpy().tobytes()
        entries.append({"name": name, "enc": enc, "shape": list(x.shape), "res": "host", "parts": {"data": [off, len(b)]}})
        blobs.append(b + b"\0" * ((-len(b)) % 256))
        off += len(blobs[-1])
    h = json.dumps({"version": 1, "config": config, "tensors": entries}).encode()
    D = (24 + len(h) + 4095) // 4096 * 4096
    with open(path, "wb") as f:
        f.write(b"SCORIA\0\1" + struct.pack("<QQ", len(h), D) + h + b"\0" * (D - 24 - len(h)) + b"".join(blobs))


def test_reads_visual_tensors(tmp_path):
    w = torch.randn(4, 6).to(torch.bfloat16)
    b = torch.randn(4)
    p = tmp_path / "x.scoria"
    write_pack(p, {"model.visual.blk.weight": ("bf16", w), "model.visual.blk.bias": ("f32", b),
                   "layers.0.other": ("f32", torch.zeros(2))}, {"vision_config": {"depth": 1}})
    sd, cfg = v.read_pack_visual(str(p))
    assert set(sd) == {"blk.weight", "blk.bias"}
    assert torch.equal(sd["blk.weight"], w) and torch.equal(sd["blk.bias"], b.to(torch.bfloat16))
    assert cfg["vision_config"] == {"depth": 1}


def test_pack_without_vision(tmp_path):
    p = tmp_path / "nv.scoria"
    write_pack(p, {"layers.0.other": ("f32", torch.zeros(2))}, {})
    assert v.read_pack_visual(str(p)) == (None, None)


def test_encoder_prefers_complete_checkpoint(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.visual.a": "s1.safetensors"}}))
    enc = v.VisionEncoderCPU(str(tmp_path), "pack.scoria")
    assert enc._checkpoint_has_visual() is False          # the shard is missing: the pack is used
    (tmp_path / "s1.safetensors").write_bytes(b"")
    assert enc._checkpoint_has_visual() is True
