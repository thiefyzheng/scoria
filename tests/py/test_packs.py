"""tools/packs.py: the pack manifest, hardware targets, the live copy, and the weights update check (no network)."""

import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import pack_check as pc  # noqa: E402
import packs  # noqa: E402
import setup  # noqa: E402

BIG = {"ram_gib": 62.2, "vram_total_gib": 24.0, "vram_free_gib": 23.5, "gpu_card": "card0"}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv("SCORIA_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def test_shipped_manifest_is_valid_and_matches_constants():
    m = packs.shipped()
    assert packs.valid(m)
    files = {p["file"] for p in m["packs"]}
    assert {setup.PACK_IQ5, setup.PACK_Q4, setup.PACK_Q5} <= files
    assert setup.PACK_SIZE_BYTES[setup.PACK_IQ5] == 47_951_664_384
    assert [p["file"] for p in m["packs"] if p["status"] == "default"] == [setup.PACK_IQ5]


@pytest.mark.parametrize("ram,vram,pack,profile", [
    (62.2, 23.5, setup.PACK_IQ5, "iq5"),
    (62.2, 21.0, setup.PACK_Q4, "desktop"),
    (31.2, 23.5, setup.PACK_Q4, "ram32"),
    (31.2, 21.0, setup.PACK_Q4, "ram32"),     # RAM decides first, as before
    (None, None, setup.PACK_IQ5, "iq5"),      # nothing known: the default
    (None, 21.0, setup.PACK_Q4, "desktop"),
    (31.2, None, setup.PACK_Q4, "ram32"),
])
def test_targets(ram, vram, pack, profile):
    rec = packs.recommend({"ram_gib": ram, "vram_free_gib": vram})
    assert (rec["pack"], rec["profile"]) == (pack, profile)


def test_deprecated_pack_never_recommended():
    m = copy.deepcopy(packs.shipped())
    for p in m["packs"]:
        if p["file"] == setup.PACK_Q5:
            p["targets"] = [{"name": "any", "profile": "q5-stream"}]
            p["generation"] = 9
    assert packs.recommend(BIG, m)["pack"] == setup.PACK_IQ5


def test_new_pack_from_live_manifest_reaches_install():
    """A pack added to packs.json on Hugging Face is recommended without a code update."""
    live = copy.deepcopy(packs.shipped())
    live["packs"].insert(0, {"file": "qwen4-new-32g.scoria", "size": 30_000_000_000, "generation": 3,
                             "status": "supported", "targets": [{"name": "32 GiB", "profile": "ram32",
                                                                 "ram_gib_max": 44.0, "reason": "new 32 GiB pack"}]})
    m = packs.manifest(now=0, fetch=lambda: live)
    rec = setup.recommend({"ram_gib": 31.2, "vram_free_gib": 23.5}, m)
    assert rec["pack"] == "qwen4-new-32g.scoria" and rec["profile"] == "ram32"
    out = pc.check("/m/" + setup.PACK_Q4, "ram32", {"ram_gib": 31.2, "vram_free_gib": 23.5}, manifest=m,
                   tree={"qwen4-new-32g.scoria": {"size": 1, "sha256": None}})
    assert any("better pack" in l and "qwen4-new-32g" in l for l in out)


def test_live_manifest_cached_and_falls_back():
    calls = []
    live = packs.shipped()
    assert packs.manifest(now=0, fetch=lambda: calls.append(1) or live) == live
    assert packs.manifest(now=60, fetch=lambda: calls.append(1) or live) == live and len(calls) == 1
    # malformed live copy: the shipped one
    assert packs.manifest(now=10 ** 9, fetch=lambda: {"schema": 99}) == packs.shipped()


def test_offline_and_disabled_use_shipped(monkeypatch):
    def boom():
        raise OSError("offline")
    assert packs.manifest(now=0, fetch=boom) == packs.shipped()
    monkeypatch.setenv("SCORIA_NO_UPDATE_CHECK", "1")
    assert packs.manifest(now=0, fetch=lambda: pytest.fail("fetched while disabled")) == packs.shipped()


def write_pack(tmp_path, name="p.scoria", data=b"x" * 10, sha=None):
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_bytes(data)
    if sha:
        meta = d / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / (name + ".metadata")).write_text(f"c93e56b88723044caa5fb44d752795e41f7a0cc8\n{sha}\n1796773949.8\n")
    return str(f)


A = "a" * 64
B = "b" * 64


def test_weights_current_by_hash(tmp_path):
    p = write_pack(tmp_path, sha=A)
    assert packs.local_sha256(p) == A
    assert packs.weights_update(p, {"p.scoria": {"size": 10, "sha256": A}}) is None


def test_weights_republished_by_hash(tmp_path):
    p = write_pack(tmp_path, sha=A)
    why = packs.weights_update(p, {"p.scoria": {"size": 10, "sha256": B}})
    assert why and "aaaaaaaaaaaa -> bbbbbbbbbbbb" in why


def test_weights_size_fallback_without_metadata(tmp_path):
    p = write_pack(tmp_path)
    assert packs.local_sha256(p) is None
    assert packs.weights_update(p, {"p.scoria": {"size": 10, "sha256": B}}) is None        # same size: cannot tell
    assert "different size" in packs.weights_update(p, {"p.scoria": {"size": 11, "sha256": B}})


def test_weights_unknown_or_custom(tmp_path):
    p = write_pack(tmp_path, sha=A)
    assert packs.weights_update(p, None) is None
    assert packs.weights_update(p, {"other.scoria": {"size": 1, "sha256": B}}) is None


def test_weights_notice_from_check(tmp_path):
    p = write_pack(tmp_path, name=setup.PACK_IQ5, sha=A)
    out = pc.check(p, "iq5", BIG, tree={setup.PACK_IQ5: {"size": 10, "sha256": B}})
    assert len(out) == 1 and "newer" in out[0] and "hf download" in out[0] and setup.PACK_IQ5 in out[0]


def test_published_parses_hf_tree():
    tree = [{"type": "file", "path": "a.scoria", "size": 5, "lfs": {"oid": A, "size": 5}},
            {"type": "file", "path": "config.json", "size": 2},
            {"type": "directory", "path": "imatrix"}]
    got = packs.published(repo="x/y", now=0, fetch=lambda repo: tree)
    assert got == {"a.scoria": {"size": 5, "sha256": A}, "config.json": {"size": 2, "sha256": None}}
