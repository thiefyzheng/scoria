"""Standard XDG runtime directory and config helpers for scoria.

Pure Python stdlib with zero import-time I/O; all environment lookups happen at
call time so tests can isolate paths with monkeypatch.setenv.
"""
import json
import os
import tempfile


def _xdg(env_var, fallback_rel):
    val = os.environ.get(env_var, "").strip()
    if val:
        return os.path.join(os.path.expanduser(val), "scoria")
    return os.path.join(os.path.expanduser("~"), fallback_rel, "scoria")


def config_dir():
    override = os.environ.get("SCORIA_CONFIG_DIR", "").strip()
    if override:
        return os.path.expanduser(override)
    return _xdg("XDG_CONFIG_HOME", ".config")


def config_path():
    return os.path.join(config_dir(), "config.json")


def cache_dir():
    return _xdg("XDG_CACHE_HOME", ".cache")


def state_dir():
    return _xdg("XDG_STATE_HOME", os.path.join(".local", "state"))


def data_dir():
    return _xdg("XDG_DATA_HOME", os.path.join(".local", "share"))


def models_dir():
    env_dirs = os.environ.get("SCORIA_MODELS_DIR", "").strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            p = part.strip()
            if p:
                return os.path.expanduser(p)
    return os.path.join(data_dir(), "models")


def default_kv_cache_dir():
    return os.path.join(cache_dir(), "kvcache")


def load_config(path=None):
    target = path or config_path()
    try:
        with open(target) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(data, path=None):
    target = path or config_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, target)
    return target


def resolve_log_path(cfg=None):
    env_log = os.environ.get("SCORIA_LOG", "").strip()
    if env_log:
        return os.path.expanduser(env_log)
    cfg = load_config() if cfg is None else cfg
    val = cfg.get("log")
    if isinstance(val, str) and val.strip():
        return os.path.expanduser(val.strip())
    return os.path.join(state_dir(), "serve-log.jsonl")


def resolve_cache_dir(cfg=None):
    if "SCORIA_CACHE_DIR" in os.environ:
        raw = os.environ["SCORIA_CACHE_DIR"].strip()
        return os.path.expanduser(raw) if raw else ""
    cfg = load_config() if cfg is None else cfg
    val = cfg.get("cache_dir")
    if isinstance(val, str) and val.strip():
        return os.path.expanduser(val.strip())
    return ""


def resolve_model_dir(workspace=None, cfg=None):
    cfg = load_config() if cfg is None else cfg
    val = cfg.get("model_dir")
    if isinstance(val, str) and val.strip():
        return os.path.expanduser(val.strip())
    if workspace:
        ws_dir = os.path.join(workspace, "Qwen4-35B-A3B")
        if os.path.isdir(ws_dir):
            return ws_dir
    xdg_dir = os.path.join(models_dir(), "Qwen4-35B-A3B-scoria")
    if os.path.isdir(xdg_dir):
        return xdg_dir
    return xdg_dir


def configured_model_dirs(extra=None, workspace=None, root=None, cwd=None, cfg=None):
    """Ordered, deduplicated list of directories to scan for compatible models."""
    out = []
    seen = set()

    def _add(p):
        if not p:
            return
        expanded = os.path.expanduser(p)
        key = os.path.abspath(expanded)
        if key in seen:
            return
        seen.add(key)
        out.append(expanded)

    if extra:
        for p in extra:
            _add(p)

    env_dirs = os.environ.get("SCORIA_MODELS_DIR", "")
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            if part.strip():
                _add(part.strip())

    cfg = load_config() if cfg is None else cfg
    cfg_dirs = cfg.get("models_dirs")
    if isinstance(cfg_dirs, list):
        for p in cfg_dirs:
            if isinstance(p, str) and p.strip():
                _add(p.strip())

    default_md = os.path.join(data_dir(), "models")
    if os.path.isdir(default_md):
        _add(default_md)

    skip_cwd = {
        os.path.abspath("/"),
        os.path.abspath(os.path.expanduser("~")),
        os.path.abspath(tempfile.gettempdir()),
    }
    for fallback in (workspace, root):
        _add(fallback)
    if cwd and os.path.abspath(os.path.expanduser(cwd)) not in skip_cwd:
        _add(cwd)
    return out
