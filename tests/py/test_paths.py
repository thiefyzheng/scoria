"""Tests for tools/paths.py XDG directory resolution and config helpers."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import paths


def test_xdg_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SCORIA_MODELS_DIR", raising=False)
    monkeypatch.delenv("SCORIA_LOG", raising=False)
    monkeypatch.delenv("SCORIA_CACHE_DIR", raising=False)

    assert paths.config_dir() == str(tmp_path / "cfg" / "scoria")
    assert paths.config_path() == str(tmp_path / "cfg" / "scoria" / "config.json")
    assert paths.cache_dir() == str(tmp_path / "cache" / "scoria")
    assert paths.state_dir() == str(tmp_path / "state" / "scoria")
    assert paths.data_dir() == str(tmp_path / "data" / "scoria")
    assert paths.models_dir() == str(tmp_path / "data" / "scoria" / "models")
    assert paths.default_kv_cache_dir() == str(tmp_path / "cache" / "scoria" / "kvcache")
    assert paths.resolve_log_path({}) == str(tmp_path / "state" / "scoria" / "serve-log.jsonl")
    assert paths.resolve_cache_dir({}) == ""


def test_config_roundtrip_and_resilience(monkeypatch, tmp_path):
    cfg_file = tmp_path / "cfg" / "config.json"
    assert paths.load_config(str(cfg_file)) == {}

    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("{not json")
    assert paths.load_config(str(cfg_file)) == {}

    cfg_file.write_text(json.dumps(["not", "a", "dict"]))
    assert paths.load_config(str(cfg_file)) == {}

    data = {"models_dirs": [str(tmp_path / "m1")], "cache_dir": str(tmp_path / "kv"), "port": 9001}
    paths.save_config(data, str(cfg_file))
    assert paths.load_config(str(cfg_file)) == data


def test_env_precedence_over_config(monkeypatch, tmp_path):
    cfg = {"log": str(tmp_path / "cfg.log"), "cache_dir": str(tmp_path / "cfg-kv")}
    monkeypatch.delenv("SCORIA_LOG", raising=False)
    monkeypatch.delenv("SCORIA_CACHE_DIR", raising=False)
    assert paths.resolve_log_path(cfg) == str(tmp_path / "cfg.log")
    assert paths.resolve_cache_dir(cfg) == str(tmp_path / "cfg-kv")

    monkeypatch.setenv("SCORIA_LOG", str(tmp_path / "env.log"))
    monkeypatch.setenv("SCORIA_CACHE_DIR", "")
    assert paths.resolve_log_path(cfg) == str(tmp_path / "env.log")
    assert paths.resolve_cache_dir(cfg) == ""


def test_configured_model_dirs_order_and_dedup(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    default_md = tmp_path / "data" / "scoria" / "models"
    default_md.mkdir(parents=True)
    m_extra = tmp_path / "extra"
    m_env = tmp_path / "env"
    m_cfg = tmp_path / "cfg"
    m_ws = tmp_path / "ws"

    monkeypatch.setenv("SCORIA_MODELS_DIR", os.pathsep.join([str(m_env), "", str(m_extra)]))
    cfg = {"models_dirs": [str(m_cfg), str(m_env)]}
    dirs = paths.configured_model_dirs(
        extra=[str(m_extra)],
        workspace=str(m_ws),
        root=str(m_ws),
        cwd=str(m_cfg),
        cfg=cfg,
    )
    assert dirs == [str(m_extra), str(m_env), str(m_cfg), str(default_md), str(m_ws)]


def test_configured_model_dirs_skips_home_and_tmp_as_cwd(monkeypatch, tmp_path):
    import tempfile
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("SCORIA_MODELS_DIR", raising=False)
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    home = os.path.expanduser("~")
    tmp = tempfile.gettempdir()

    assert home not in paths.configured_model_dirs(cwd=home, cfg={})
    assert tmp not in paths.configured_model_dirs(cwd=tmp, cfg={})
    assert tmp in paths.configured_model_dirs(extra=[tmp], cwd=tmp, cfg={})
