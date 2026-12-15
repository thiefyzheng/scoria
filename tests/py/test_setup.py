"""Zero-GPU tests for tools/setup.py and tools/serve.py --setup delegation.

Run: python3 -m pytest -q tests/py/test_setup.py tests/py/test_serve.py
"""
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import serve  # noqa: E402
import setup  # noqa: E402


def _hw(ram_gib=64.0, vram_total_gib=24.0, vram_free_gib=23.8, disk_free_gib=100.0, engine_built=True):
    vram_used = (vram_total_gib - vram_free_gib) if (vram_total_gib is not None and vram_free_gib is not None) else None
    return {
        "ram_gib": ram_gib,
        "disk_free_gib": disk_free_gib,
        "vram_total_gib": vram_total_gib,
        "vram_used_gib": vram_used,
        "vram_free_gib": vram_free_gib,
        "gpu_card": "card0" if vram_total_gib is not None else None,
        "vram_source": "sysfs" if vram_total_gib is not None else None,
        "engine_bin": "/repo/build/scoria-serve",
        "engine_built": engine_built,
    }


# ----------------------------------------------------------------------------------------------- recommendation engine
def test_recommend_64g_ram_23_8g_vram_picks_iq5():
    rec = setup.recommend(_hw(ram_gib=64.0, vram_free_gib=23.8))
    assert rec["pack"] == "qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria"
    assert rec["profile"] == "iq5"
    assert "5.31" in rec["reason"]


def test_recommend_64g_ram_21_8g_vram_picks_desktop():
    rec = setup.recommend(_hw(ram_gib=64.0, vram_free_gib=21.8))
    assert rec["pack"] == "qwen4-35b-a3b-g4u5d5-i8g64.scoria"
    assert rec["profile"] == "desktop"
    assert "2048" in rec["reason"] or "desktop" in rec["reason"].lower()


def test_recommend_32g_ram_23_8g_vram_picks_ram32():
    rec = setup.recommend(_hw(ram_gib=32.0, vram_free_gib=23.8))
    assert rec["pack"] == "qwen4-35b-a3b-g4u5d5-i8g64.scoria"
    assert rec["profile"] == "ram32"
    assert "ple" in rec["reason"].lower() or "65k" in rec["reason"].lower()


# ----------------------------------------------------------------------------------------------- hardware probes
def test_read_ram_gib(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       67108864 kB\nMemFree:         1000000 kB\n")
    assert setup._read_ram_gib(str(meminfo)) == pytest.approx(64.0)


def test_detect_vram_sysfs_picks_largest_gpu(tmp_path):
    gib = 1024 ** 3
    igpu = tmp_path / "card0" / "device"
    dgpu = tmp_path / "card1" / "device"
    igpu.mkdir(parents=True)
    dgpu.mkdir(parents=True)
    (igpu / "mem_info_vram_total").write_text(str(int(0.5 * gib)))
    (igpu / "mem_info_vram_used").write_text(str(int(0.2 * gib)))
    (dgpu / "mem_info_vram_total").write_text(str(24 * gib))
    (dgpu / "mem_info_vram_used").write_text(str(2 * gib))

    res = setup._detect_vram_sysfs(str(tmp_path / "card*" / "device" / "mem_info_vram_total"))
    assert res["gpu_card"] == "card1"
    assert res["vram_source"] == "sysfs"
    assert res["vram_total_gib"] == pytest.approx(24.0)
    assert res["vram_used_gib"] == pytest.approx(2.0)
    assert res["vram_free_gib"] == pytest.approx(22.0)


def test_detect_vram_rocm_smi_fallback(monkeypatch):
    gib = 1024 ** 3
    payload = {
        "card0": {"VRAM Total Memory (B)": str(24 * gib), "VRAM Total Used Memory (B)": str(int(1.5 * gib))}
    }
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/rocm-smi" if name == "rocm-smi" else None)
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout=json.dumps(payload)),
    )
    res = setup._detect_vram_rocm_smi()
    assert res["vram_source"] == "rocm-smi"
    assert res["vram_total_gib"] == pytest.approx(24.0)
    assert res["vram_free_gib"] == pytest.approx(22.5)


# ----------------------------------------------------------------------------------------------- CLI & dry-run
def test_build_download_cmd_includes_pack_and_all_12_support_files():
    assert len(setup.SUPPORT_FILES) == 12
    cmd = setup.build_download_cmd("thiefyzheng/Qwen4-35B-A3B-scoria", "./out", setup.PACK_Q5)
    assert cmd[:4] == ["hf", "download", "thiefyzheng/Qwen4-35B-A3B-scoria", setup.PACK_Q5]
    assert cmd[-2:] == ["--local-dir", "./out"]
    for fname in setup.SUPPORT_FILES:
        assert fname in cmd


def test_dry_run_output_and_warnings(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(setup, "detect_hardware", lambda target_dir=setup.DEFAULT_DIR, **kw: _hw(
        ram_gib=64.0, vram_free_gib=21.8, disk_free_gib=30.0, engine_built=False
    ))
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: called.append(a))

    rc = setup.main(["--dry-run", "--dir", "/tmp/my-scoria"])
    assert rc == 0
    assert called == []

    out = capsys.readouterr().out
    assert "qwen4-35b-a3b-g4u5d5-i8g64.scoria" in out
    assert "desktop" in out
    assert "hf download thiefyzheng/Qwen4-35B-A3B-scoria qwen4-35b-a3b-g4u5d5-i8g64.scoria" in out
    assert "tiktoken.model" in out
    assert "video_preprocessor_config.json" in out
    assert "--local-dir /tmp/my-scoria" in out
    assert "python tools/serve.py /tmp/my-scoria/qwen4-35b-a3b-g4u5d5-i8g64.scoria --profile desktop" in out
    assert "WARNING:" in out
    assert "scoria-serve is not built" in out


def test_yes_runs_hf_or_warns_when_missing(monkeypatch, capsys):
    monkeypatch.setattr(setup, "detect_hardware", lambda target_dir=setup.DEFAULT_DIR, **kw: _hw())

    # Neither hf nor huggingface-cli installed -> clear pip install hint
    monkeypatch.setattr(setup.sys, "executable", "/nonexistent-venv/bin/python")
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.main(["--yes"]) == 1
    assert "pip install huggingface_hub" in capsys.readouterr().err

    # hf installed -> runs download command
    ran = []
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/hf" if name == "hf" else None)
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda cmd, check=False: (ran.append(cmd), types.SimpleNamespace(returncode=0))[1],
    )
    assert setup.main(["-y", "--dir", "./dl"]) == 0
    assert len(ran) == 1
    assert ran[0][0] == "/usr/bin/hf"
    assert ran[0][1:4] == ["download", setup.DEFAULT_HF_REPO, setup.PACK_IQ5]
    assert ran[0][-2:] == ["--local-dir", "./dl"]


def _fake_venv(tmp_path, names):
    bin_dir = tmp_path / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    py = bin_dir / "python"
    py.write_text("")
    for name in names:
        exe = bin_dir / name
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
    return bin_dir, py


def test_find_hf_cli_prefers_venv_bin_when_path_has_no_hf(monkeypatch, tmp_path):
    bin_dir, py = _fake_venv(tmp_path, ["hf"])
    monkeypatch.setattr(setup.sys, "executable", str(py))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    assert setup.find_hf_cli() == str(bin_dir / "hf")


def test_find_hf_cli_venv_huggingface_cli_and_path_fallback(monkeypatch, tmp_path):
    bin_dir, py = _fake_venv(tmp_path, ["huggingface-cli"])
    monkeypatch.setattr(setup.sys, "executable", str(py))
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/hf" if name == "hf" else None)
    # venv-local CLI wins over a global one on PATH
    assert setup.find_hf_cli() == str(bin_dir / "huggingface-cli")
    # no CLI in the venv -> PATH fallback
    monkeypatch.setattr(setup.sys, "executable", str(tmp_path / "nowhere" / "python"))
    assert setup.find_hf_cli() == "/usr/bin/hf"


def test_yes_downloads_with_venv_hf_when_path_has_no_hf(monkeypatch, tmp_path):
    bin_dir, py = _fake_venv(tmp_path, ["hf"])
    monkeypatch.setattr(setup, "detect_hardware", lambda target_dir=setup.DEFAULT_DIR, **kw: _hw())
    monkeypatch.setattr(setup.sys, "executable", str(py))
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    ran = []
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda cmd, check=False: (ran.append(cmd), types.SimpleNamespace(returncode=0))[1],
    )
    assert setup.main(["-y"]) == 0
    assert ran and ran[0][0] == str(bin_dir / "hf")


# ----------------------------------------------------------------------------------------------- download size / disk
def test_pack_sizes_and_min_disk():
    assert setup.pack_size_gb(setup.PACK_IQ5) == pytest.approx(47.95, abs=0.01)
    assert setup.pack_size_gb(setup.PACK_Q4) == pytest.approx(46.81, abs=0.01)
    assert setup.min_disk_gib(setup.PACK_IQ5) == 50.0
    assert setup.min_disk_gib(setup.PACK_Q4) == 49.0
    assert setup.min_disk_gib("unknown.scoria") == setup.MIN_DISK_GIB


def test_low_disk_warning_and_prompt_use_selected_pack_size(monkeypatch, capsys):
    monkeypatch.setattr(setup, "detect_hardware", lambda target_dir=setup.DEFAULT_DIR, **kw: _hw(disk_free_gib=45.0))
    prompts = []
    monkeypatch.setattr("builtins.input", lambda msg="": (prompts.append(msg), "n")[1])
    assert setup.main([]) == 0
    out = capsys.readouterr().out
    assert "44 GB" not in out
    assert "at least 50 GiB is recommended (~48 GB download)" in out
    assert prompts == ["\nDownload now (~48 GB)? [y/N] "]


# ----------------------------------------------------------------------------------------------- serve.py delegation
def test_serve_setup_dry_run_delegation(monkeypatch, capsys):
    monkeypatch.setattr(setup, "detect_hardware", lambda target_dir=setup.DEFAULT_DIR, **kw: _hw(
        ram_gib=64.0, vram_free_gib=23.8
    ))
    a = serve.build_parser().parse_args(["--setup"])
    assert a.setup is True and a.pack is None

    serve.main(["--setup", "--dry-run"])
    out = capsys.readouterr().out
    assert "qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria" in out
    assert "--profile iq5" in out
    assert "hf download" in out


def test_serve_init_still_requires_pack_without_setup():
    with pytest.raises(SystemExit) as exc:
        serve.init([])
    assert exc.value.code == 2
