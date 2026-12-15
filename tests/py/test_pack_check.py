"""tools/pack_check.py: pack / profile advice from the hardware, hardware changes, compute-held VRAM (no GPU)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import pack_check as pc  # noqa: E402
import setup  # noqa: E402

BIG = {"ram_gib": 62.2, "vram_total_gib": 24.0, "vram_free_gib": 23.5, "gpu_card": "card0"}   # iGPU drives the display
DESK = dict(BIG, vram_free_gib=21.0)                                                          # XTX drives the desktop
SMALL = dict(BIG, ram_gib=31.2)                                                               # 32 GB RAM
ALL = {setup.PACK_IQ5, setup.PACK_Q4, setup.PACK_Q5}


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv("SCORIA_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def run(pack, profile, hw, files=ALL):
    return pc.check("/m/" + pack, profile, hw, files=files)


def test_fits_quiet():
    assert run(setup.PACK_IQ5, "iq5", BIG) == []
    assert run(setup.PACK_Q4, "ram32", SMALL) == []
    assert run(setup.PACK_Q4, "desktop", DESK) == []


def test_upgrade_offered():
    out = run(setup.PACK_Q4, "desktop", BIG)
    assert len(out) == 1 and "better pack" in out[0] and setup.PACK_IQ5 in out[0] and "--profile iq5" in out[0]


def test_deprecated_pack_upgrade():
    assert setup.PACK_IQ5 in run(setup.PACK_Q5, "q5-stream", BIG)[0]


def test_upgrade_only_when_published():
    assert run(setup.PACK_Q4, "desktop", BIG, files={setup.PACK_Q4}) == []


def test_ram_removed_warns_even_if_downgrade():
    run(setup.PACK_IQ5, "iq5", BIG)                       # last start: 62 GiB
    out = run(setup.PACK_IQ5, "iq5", SMALL)
    assert "Hardware changed" in out[0] and "RAM 62 GiB -> 31 GiB" in out[0]
    assert "no longer fits" in out[1] and setup.PACK_Q4 in out[1] and "ram32" in out[1]


def test_ram_added_upgrade_with_change_line():
    run(setup.PACK_Q4, "ram32", SMALL)
    out = run(setup.PACK_Q4, "ram32", BIG)
    assert "RAM 31 GiB -> 62 GiB" in out[0] and "better pack" in out[1]


def test_profile_only_mismatch_after_change():
    run(setup.PACK_Q4, "desktop", DESK)
    out = run(setup.PACK_Q4, "desktop", dict(SMALL, vram_free_gib=21.0, vram_total_gib=20.0))
    assert any("ram32" in l for l in out)


def test_custom_pack_never_second_guessed():
    assert run("my-finetune-iq5.scoria", "iq5", SMALL) == []


def test_disabled(monkeypatch):
    monkeypatch.setenv("SCORIA_NO_UPDATE_CHECK", "1")
    assert run(setup.PACK_Q4, "desktop", BIG) == []


def test_first_start_has_no_change_line():
    out = run(setup.PACK_IQ5, "iq5", SMALL)
    assert not any("Hardware changed" in l for l in out)


def fake_sys(tmp_path, held_bytes, minor=129, gpu_id="29222"):
    root = tmp_path / "sys"
    (root / "class/drm/card0/device/drm" / f"renderD{minor}").mkdir(parents=True)
    node = root / "class/kfd/kfd/topology/nodes/1"
    node.mkdir(parents=True)
    (node / "properties").write_text(f"location_id 2560\ndrm_render_minor {minor}\n")
    (node / "gpu_id").write_text(gpu_id + "\n")
    other = root / "class/kfd/kfd/topology/nodes/0"   # the CPU node
    other.mkdir(parents=True)
    (other / "properties").write_text("drm_render_minor 0\n")
    (other / "gpu_id").write_text("0\n")
    for i, b in enumerate(held_bytes):
        p = root / f"class/kfd/kfd/proc/{1000 + i}"
        p.mkdir(parents=True)
        (p / f"vram_{gpu_id}").write_text(str(b))
    return str(root)


def test_compute_vram_counted_as_free(tmp_path):
    root = fake_sys(tmp_path, [22 * 1024 ** 3, 1024 ** 3])
    hw = pc.machine_hardware(dict(BIG, vram_free_gib=0.5), sys_root=root)
    assert hw["vram_compute_held_gib"] == pytest.approx(23.0)
    assert hw["vram_free_gib"] == pytest.approx(23.5)
    assert setup.recommend(hw)["profile"] == "iq5"     # not "desktop" because another engine holds the card


def test_compositor_vram_still_counts(tmp_path):
    root = fake_sys(tmp_path, [])
    hw = pc.machine_hardware(dict(DESK), sys_root=root)
    assert setup.recommend(hw)["profile"] == "desktop"


def test_no_kfd_is_harmless(tmp_path):
    assert pc.machine_hardware(dict(DESK), sys_root=str(tmp_path / "nothing"))["vram_free_gib"] == 21.0


def test_hf_files_cached(tmp_path):
    calls = []
    f = lambda repo: calls.append(repo) or ["a.scoria"]
    assert pc.hf_files(now=0, fetch=f) == {"a.scoria"}
    assert pc.hf_files(now=60, fetch=f) == {"a.scoria"} and len(calls) == 1
    assert pc.hf_files(now=pc.HF_TTL_S + 1, fetch=f) and len(calls) == 2


def test_hf_unreachable_is_none():
    def boom(repo):
        raise OSError("offline")
    assert pc.hf_files(now=0, fetch=boom) is None
