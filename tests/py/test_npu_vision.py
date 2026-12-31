"""Exercise worker framing and vision routing without OpenVINO or devices."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import npu_vision
from glimmer_vision import GlimmerVision
from nano_vision import NanoVision


@pytest.mark.parametrize(
    "kind,cls,width", [("nano", NanoVision, 3072), ("glimmer", GlimmerVision, 6656)]
)
def test_npu_rgb_cache(monkeypatch, kind, cls, width):
    monkeypatch.setenv("SCORIA_VISION_DISK_CACHE_MB", "0")
    tok = Mock(_vocab={"[IMG]": 1, "[IMG_END]": 2})
    tok.encode.return_value = [1, 2, 3]
    proc = Mock(
        stdin=io.BytesIO(),
        stdout=io.BytesIO(
            b'{"ready":true}\n'
            + json.dumps({"shape": [1, width]}).encode()
            + b"\n"
            + np.ones(width, np.float32).tobytes()
        ),
    )
    spawn = Mock(return_value=proc)
    monkeypatch.setattr(npu_vision.subprocess, "Popen", spawn)
    enc = cls("library", "model", "projector", "npu", tok)
    assert spawn.call_args.args[0][-3:] == [kind, "projector", "library"]
    im = Image.new("RGB", (3, 2), "red")
    for _ in range(2):
        _, rows, _ = enc.encode_with_hash(im)
        assert rows.shape == (1, width)
        assert np.all(rows == 1)
    assert proc.stdin.getvalue() == b"[2, 3]\n" + im.tobytes()
    enc.close()
    enc.close()
    proc.wait.assert_called_once()


def test_npu_startup_error(monkeypatch):
    proc = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(b'{"error":"missing device"}\n'))
    monkeypatch.setattr(npu_vision.subprocess, "Popen", Mock(return_value=proc))
    with pytest.raises(RuntimeError, match="missing device"):
        npu_vision.NPUVision("qwen", "checkpoint")
    proc.wait.assert_called_once()


def test_qwen_patch_transport(monkeypatch):
    proc = Mock(
        stdin=io.BytesIO(),
        stdout=io.BytesIO(
            b'{"ready":true}\n{"shape":[1,2048]}\n'
            + np.ones(2048, np.float32).tobytes()
        ),
    )
    monkeypatch.setattr(npu_vision.subprocess, "Popen", Mock(return_value=proc))
    enc = npu_vision.NPUVision("qwen", "checkpoint")
    patches = np.ones((4, 1536), np.float32)
    with pytest.raises(ValueError, match="patch array"):
        enc.encode(patches, (2, 4))
    assert enc.encode(patches, (2, 2)).shape == (1, 2048)
    assert proc.stdin.getvalue() == b"[2, 2]\n" + patches.astype(np.float16).tobytes()
    enc.close()
