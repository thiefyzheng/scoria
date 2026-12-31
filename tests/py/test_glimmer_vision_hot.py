"""XTX projector lifetime tests without GPU dependencies."""
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import glimmer_vision as gv


@pytest.fixture
def vision(monkeypatch, tmp_path):
    create = gv.tempfile.NamedTemporaryFile
    monkeypatch.setattr(gv.tempfile, "NamedTemporaryFile",
                        lambda **opts: create(**{**opts, "dir": tmp_path}))
    v = gv.GlimmerVision.__new__(gv.GlimmerVision)
    v.lock = threading.RLock()
    v.tokens = (1, 2, 3)
    v.ctx = 17
    events = []
    v._batch = lambda ctx, active: events.append((ctx, active))

    def encode(image):
        with v.lock:
            events.append(image)
            return b"row"

    v.encode = encode
    v.encode_url = lambda url, loader: (encode(loader(url)), "hash")
    yield v, events
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("urls", [True, False])
def test_one_batch_per_multi_image_request(vision, urls):
    v, events = vision
    for images in [["a"], ["a", "b"]]:
        prompt = [2] * len(images)
        if urls:
            _, (path, _) = v.prepare_urls(prompt, images, str, 100)
        else:
            _, (path, _) = v.prepare(prompt, iter(images), 100)
        Path(path).unlink()
    assert events == ["a", (17, True), "a", "b", (17, False)]


def test_batch_ends_even_on_loader_failure(vision):
    v, events = vision

    def load(url):
        if url == "b":
            raise RuntimeError("load failed")
        return url

    with pytest.raises(RuntimeError, match="load failed"):
        v.prepare_urls([2, 2], ["a", "b"], load, 100)
    assert events == [(17, True), "a", (17, False)]


def test_batch_ends_on_context_overflow(vision):
    v, events = vision
    with pytest.raises(ValueError, match="context window"):
        v.prepare([2, 2], ["a", "b"], 6)
    assert events == [(17, True), "a", (17, False)]
