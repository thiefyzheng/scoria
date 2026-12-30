"""Unified command-line interface for scoria.

Pure Python stdlib with zero import-time side effects (tests import this module).
Dispatches subcommands to the native HIP binaries and Python tools inside the
scoria checkout while keeping all extra flags verbatim.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

VERSION = "0.3.2"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_URL = "http://127.0.0.1:8090"

USAGE = """usage: scoria <command> [args...]

Commands:
  serve [args...]      Start OpenAI-compatible HTTP server (tools/serve.py)
  run [args...]        Run native CLI inference (build/scoria-run)
  info [args...]       Inspect a .scoria pack (build/scoria-info)
  dashboard [args...]  Start live telemetry dashboard (tools/dashboard.py)
  chat [args...]       Start standalone browser chat UI (tools/chat_ui.py)
  status [args...]     Check health/phase of a running scoria server
  build [args...]      Configure and build HIP binaries (cmake)
  setup [args...]      Run hardware-scanning .scoria pack wizard (tools/setup.py)
  update [args...]     Pull latest main, rebuild, and refresh deps
  convert [args...]    Convert HF BF16 / GGUF experts to .scoria (convert/convert.py)
  version              Print scoria version
  help [command]       Show this help or help for a subcommand

Examples:
  scoria build
  scoria serve /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --dflash /path/to/dflash.gguf --ctx 1048576 --kv 8
  scoria dashboard --port 8095 --backend http://127.0.0.1:8090
  scoria status
  scoria update
"""


def _is_exec(path):
    return os.path.isfile(path) and os.access(path, os.X_OK)


def pick_python(root=ROOT, need_ml=False):
    """Choose the Python interpreter for tool subcommands."""
    env_py = os.environ.get("SCORIA_PYTHON", "").strip()
    if env_py:
        return env_py
    venv_py = os.path.join(root, ".venv", "bin", "python")
    if _is_exec(venv_py):
        return venv_py
    if need_ml:
        sibling = os.path.join(os.path.dirname(root), "venv-conv", "bin", "python")
        if _is_exec(sibling):
            return sibling
    return sys.executable


def git_short_sha(root=ROOT):
    try:
        r = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2.0,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _fmt_dur(sec):
    if sec is None:
        return ""
    s = max(0, int(round(float(sec))))
    if s < 60:
        return f"{s}s"
    m, rem = divmod(s, 60)
    if m < 60:
        return f"{m}m {rem}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


def _get_json(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _cmd_build(args, root=ROOT):
    ap = argparse.ArgumentParser(prog="scoria build", description="Configure and build scoria HIP binaries.")
    ap.add_argument("--cuda", action="store_true", help="enable optional CUDA offload (-DSCORIA_CUDA=ON)")
    ap.add_argument("--arch", default="gfx1100", help="HIP target architecture (default: gfx1100)")
    ap.add_argument("-j", "--jobs", type=int, default=0, help="parallel build jobs (0 = cmake default)")
    ns = ap.parse_args(args)

    build_dir = os.path.join(root, "build")
    cfg = ["cmake", "-S", root, "-B", build_dir, f"-DCMAKE_HIP_ARCHITECTURES={ns.arch}"]
    if ns.cuda:
        cfg.append("-DSCORIA_CUDA=ON")
    r = subprocess.run(cfg)
    if r.returncode != 0:
        return r.returncode

    bld = ["cmake", "--build", build_dir, "-j"]
    if ns.jobs > 0:
        bld.append(str(ns.jobs))
    return subprocess.run(bld).returncode


def _cmd_status(args):
    ap = argparse.ArgumentParser(prog="scoria status", description="Check a running scoria server.")
    ap.add_argument("--url", default=os.environ.get("SCORIA_URL", DEFAULT_URL), help="server base URL")
    ap.add_argument("--json", action="store_true", help="print raw JSON status")
    ap.add_argument("--timeout", type=float, default=3.0, help="HTTP timeout in seconds")
    ns = ap.parse_args(args)

    base = ns.url.rstrip("/")
    try:
        health = _get_json(base + "/health", timeout=ns.timeout)
    except (OSError, urllib.error.URLError, ValueError) as e:
        out = {"online": False, "url": base, "error": str(e)}
        if ns.json:
            print(json.dumps(out))
        else:
            print(f"scoria offline ({base}): {e}")
        return 1

    model = ""
    try:
        models = _get_json(base + "/v1/models", timeout=ns.timeout).get("data") or []
        if models and isinstance(models[0], dict):
            model = models[0].get("id") or ""
    except (OSError, urllib.error.URLError, ValueError):
        pass

    payload = dict(health)
    payload["url"] = base
    payload["online"] = health.get("status") == "ok"
    if model:
        payload["model"] = model

    if ns.json:
        print(json.dumps(payload))
        return 0 if payload["online"] else 1

    phase = health.get("phase") or ("idle" if health.get("loaded") else "unloaded")
    detail = health.get("phase_detail") or {}
    extra = ""
    if phase == "vision" and detail.get("images"):
        done = detail.get("done")
        extra = f" ({done}/{detail['images']} img)" if done is not None else f" ({detail['images']} img)"
    elif phase == "decoding" and detail.get("gen") is not None:
        extra = f" ({detail['gen']} tok)"
    elif phase == "prefilling" and detail.get("prompt"):
        extra = f" ({detail['prompt']} tok)"
    elif phase in ("loading", "draining") and health.get("phase_s") is not None:
        extra = f" ({health['phase_s']}s)"

    state = "online" if payload["online"] else str(health.get("status") or "error")
    print(f"scoria {state} · {base}")
    if model:
        print(f"  model:     {model}")
    print(f"  phase:     {phase}{extra}")
    if health.get("ctx"):
        print(f"  ctx:       {health['ctx']:,} tok")
    if health.get("last_load_s") is not None:
        print(f"  last load: {health['last_load_s']} s")
    if phase not in ("prefilling", "decoding", "vision", "loading", "draining") and health.get("idle_s") is not None:
        print(f"  idle:      {_fmt_dur(health['idle_s'])}")
    return 0 if payload["online"] else 1


def _exec_target(argv, exec_fn):
    exec_fn(argv[0], argv)
    return 0


def _resolve_exec(cmd, rest, root=ROOT):
    """Return argv to exec for delegated subcommands, or None for non-exec commands."""
    if cmd == "serve":
        return [pick_python(root, need_ml=True), "-u", os.path.join(root, "tools", "serve.py"), *rest]
    if cmd == "dashboard":
        return [pick_python(root, need_ml=False), os.path.join(root, "tools", "dashboard.py"), *rest]
    if cmd == "chat":
        return [pick_python(root, need_ml=False), os.path.join(root, "tools", "chat_ui.py"), *rest]
    if cmd == "setup":
        return [pick_python(root, need_ml=False), os.path.join(root, "tools", "setup.py"), *rest]
    if cmd == "update":
        return [pick_python(root, need_ml=False), os.path.join(root, "tools", "serve.py"), "--update", *rest]
    if cmd == "convert":
        return [pick_python(root, need_ml=True), os.path.join(root, "convert", "convert.py"), *rest]
    if cmd in ("run", "info"):
        binary = os.path.join(root, "build", f"scoria-{cmd}")
        if not _is_exec(binary):
            print(f"scoria: missing binary {binary} (run `scoria build` first)", file=sys.stderr)
            return False
        return [binary, *rest]
    return None


def main(argv=None, root=ROOT, exec_fn=os.execv):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0
    cmd, rest = args[0], args[1:]

    if cmd in ("version", "-V", "--version"):
        sha = git_short_sha(root)
        print(f"scoria {VERSION} ({sha})" if sha else f"scoria {VERSION}")
        return 0

    if cmd == "help":
        if not rest:
            print(USAGE, end="")
            return 0
        return main([rest[0], "--help"], root=root, exec_fn=exec_fn)

    if cmd == "build":
        return _cmd_build(rest, root=root)

    if cmd == "status":
        return _cmd_status(rest)

    target = _resolve_exec(cmd, rest, root=root)
    if target is False:
        return 1
    if target is not None:
        return _exec_target(target, exec_fn)

    print(f"scoria: unknown command '{cmd}' (run `scoria help` for usage)", file=sys.stderr)
    return 2
