"""Unified command-line interface for scoria.

Pure Python stdlib with zero import-time side effects (tests import this module).
Dispatches subcommands to the native HIP binaries and Python tools inside the
scoria checkout while keeping all extra flags verbatim.
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

try:
    import paths
except ImportError:
    from tools import paths

VERSION = "0.3.2"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_URL = "http://127.0.0.1:8090"

USAGE = """usage: scoria <command> [args...]

Commands:
  serve [args...]      Start OpenAI-compatible HTTP server (tools/serve.py)
  ui [args...]         Start WebUI + API server with no model loaded (load from browser)
  run [args...]        Run native CLI inference (build/scoria-run)
  info [args...]       Inspect a .scoria pack (build/scoria-info)
  dashboard [args...]  Start live telemetry dashboard (tools/dashboard.py)
  chat [args...]       Start standalone browser chat UI (tools/chat_ui.py)
  status [args...]     Check health/phase of a running scoria server
  build [args...]      Configure and build HIP binaries (cmake)
  setup [args...]      Run hardware-scanning .scoria pack wizard (tools/setup.py)
  update [args...]     Pull latest main, rebuild, and refresh deps
  convert [args...]    Convert HF BF16 / GGUF experts to .scoria (convert/convert.py)
  paths [--json]       Show resolved XDG directories and model search paths
  config [args...]     View or update ~/.config/scoria/config.json
  version              Print scoria version
  help [command]       Show this help or help for a subcommand

Examples:
  scoria build
  scoria ui --models-dir /path/to/models --open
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
    ap.add_argument("--igpu", action="store_true", help="build Vulkan integrated GPU vision encoders")
    ap.add_argument("--arch", default="gfx1100", help="HIP target architecture (default: gfx1100)")
    ap.add_argument("-j", "--jobs", type=int, default=0, help="parallel build jobs (0 = cmake default)")
    ns = ap.parse_args(args)

    build_dir = os.path.join(root, "build")
    cfg = ["cmake", "-S", root, "-B", build_dir, f"-DCMAKE_HIP_ARCHITECTURES={ns.arch}"]
    if ns.cuda:
        cfg.append("-DSCORIA_CUDA=ON")
    if ns.igpu:
        cfg.append("-DSCORIA_VULKAN_VISION=ON")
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


def _display_host(host):
    if host in ("0.0.0.0", ""):
        return "127.0.0.1"
    if host == "::":
        return "::1"
    return host


def _url_host(host):
    h = _display_host(host)
    return f"[{h}]" if ":" in h and not h.startswith("[") else h


def _wait_port(host, port, timeout=15.0, proc=None):
    deadline = time.monotonic() + timeout
    connect_host = _display_host(host)
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with socket.create_connection((connect_host, port), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def _stop_proc(proc, timeout=5.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


def _cmd_paths(args, root=ROOT):
    ap = argparse.ArgumentParser(prog="scoria paths", description="Show resolved Scoria XDG directories and config paths.")
    ap.add_argument("--json", action="store_true", help="print paths as JSON")
    ns = ap.parse_args(args)
    cfg = paths.load_config()
    ws = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(root))
    info = {
        "config": paths.config_path(),
        "models": paths.models_dir(),
        "log": paths.resolve_log_path(cfg),
        "cache": paths.cache_dir(),
        "kvcache": paths.resolve_cache_dir(cfg) or paths.default_kv_cache_dir(),
        "kvcache_configured": bool(paths.resolve_cache_dir(cfg)),
        "checkout": root,
        "models_dirs": paths.configured_model_dirs(workspace=ws, root=root, cwd=os.getcwd(), cfg=cfg),
    }
    if ns.json:
        print(json.dumps(info, indent=2))
        return 0
    print(f"config:      {info['config']}")
    print(f"models:      {info['models']}")
    print(f"log:         {info['log']}")
    print(f"cache:       {info['cache']}")
    kv_suffix = "" if info["kvcache_configured"] else " (default; unset)"
    print(f"kvcache:     {info['kvcache']}{kv_suffix}")
    print(f"checkout:    {info['checkout']}")
    print("models_dirs:")
    for d in info["models_dirs"]:
        print(f"  - {d}")
    return 0


def _cmd_config(args):
    ap = argparse.ArgumentParser(prog="scoria config", description="View or update ~/.config/scoria/config.json.")
    ap.add_argument("--show", action="store_true", help="print current config as JSON")
    ap.add_argument("--add-models-dir", action="append", default=[], metavar="DIR",
                    help="add a directory to models_dirs (repeatable)")
    ap.add_argument("--remove-models-dir", action="append", default=[], metavar="DIR",
                    help="remove a directory from models_dirs (repeatable)")
    ap.add_argument("--cache-dir", default=None, metavar="DIR", help="set default SSD KV cache directory ('' clears)")
    ap.add_argument("--clear-cache-dir", action="store_true", help="clear default SSD KV cache directory")
    ap.add_argument("--port", type=int, default=None, help="set default WebUI/dashboard port")
    ap.add_argument("--api-port", type=int, default=None, help="set default OpenAI API port")
    ap.add_argument("--host", default=None, help="set default bind host")
    ap.add_argument("--log", default=None, metavar="FILE", help="set default request log path")
    ap.add_argument("--vision-device", choices=("cpu", "5060m", "cuda", "xtx", "igpu", "npu"), default=None,
                    help="set default vision encoder device (cpu, npu (OpenVINO), igpu, 5060m, cuda, or xtx)")
    ns = ap.parse_args(args)

    cfg = paths.load_config()
    changed = False

    if ns.add_models_dir or ns.remove_models_dir:
        cur = [p for p in cfg.get("models_dirs", []) if isinstance(p, str) and p.strip()]
        seen = {os.path.abspath(os.path.expanduser(p)) for p in cur}
        for d in ns.add_models_dir:
            norm = os.path.abspath(os.path.expanduser(d))
            if norm not in seen:
                cur.append(norm)
                seen.add(norm)
                changed = True
        rem = {os.path.abspath(os.path.expanduser(d)) for d in ns.remove_models_dir}
        if rem:
            filtered = [p for p in cur if os.path.abspath(os.path.expanduser(p)) not in rem]
            if len(filtered) != len(cur):
                cur = filtered
                changed = True
        cfg["models_dirs"] = cur

    if ns.clear_cache_dir or ns.cache_dir == "":
        if "cache_dir" in cfg:
            cfg.pop("cache_dir", None)
            changed = True
    elif ns.cache_dir is not None:
        cfg["cache_dir"] = os.path.abspath(os.path.expanduser(ns.cache_dir))
        changed = True

    if ns.port is not None:
        cfg["port"] = ns.port
        changed = True
    if ns.api_port is not None:
        cfg["api_port"] = ns.api_port
        changed = True
    if ns.host is not None:
        cfg["host"] = ns.host
        changed = True
    if ns.log is not None:
        if ns.log == "":
            cfg.pop("log", None)
        else:
            cfg["log"] = os.path.abspath(os.path.expanduser(ns.log))
        changed = True
    if ns.vision_device is not None:
        cfg["vision_device"] = ns.vision_device
        changed = True

    cfg_file = paths.config_path()
    if changed:
        paths.save_config(cfg, cfg_file)
    print(f"# {cfg_file}")
    print(json.dumps(cfg, indent=2))
    return 0


def _port_available(host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _pick_port(host, preferred, explicit, avoid=()):
    if preferred not in avoid and _port_available(host, preferred):
        return preferred
    if explicit:
        return None
    for cand in range(preferred + 1, preferred + 51):
        if cand not in avoid and _port_available(host, cand):
            return cand
    return None


def _service_info(host, port, path):
    # Probe the listener directly, without following redirects or using HTTP proxies.
    conn = http.client.HTTPConnection(_display_host(host), port, timeout=0.75)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status == 200:
            info = json.loads(response.read(1024))
            if isinstance(info, dict):
                return info
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return {}


def _matching_dashboard(host, port, backend):
    info = _service_info(host, port, "/api/scoria/ui")
    return (info.get("service") == "scoria-ui" and info.get("backend") == backend
            and info.get("host") in (host, "0.0.0.0"))


def _cmd_ui(args, root=ROOT):
    cfg = paths.load_config()
    default_port = cfg["port"] if isinstance(cfg.get("port"), int) and not isinstance(cfg.get("port"), bool) else 8095
    default_api_port = cfg["api_port"] if isinstance(cfg.get("api_port"), int) and not isinstance(cfg.get("api_port"), bool) else 8090
    default_host = cfg["host"] if isinstance(cfg.get("host"), str) and cfg["host"].strip() else "127.0.0.1"
    default_vision_device = cfg["vision_device"] if cfg.get("vision_device") in ("cpu", "5060m", "cuda", "xtx", "igpu", "npu") else None

    ap = argparse.ArgumentParser(
        prog="scoria ui",
        description="Start the Scoria HTTP server and WebUI with no model loaded so you can pick and load one from the browser.",
    )
    ap.add_argument("--port", type=int, default=None, help=f"WebUI/dashboard HTTP port (default: {default_port})")
    ap.add_argument("--api-port", type=int, default=None, help=f"OpenAI API HTTP port (default: {default_api_port})")
    ap.add_argument("--host", default=default_host, help=f"HTTP bind address (default: {default_host})")
    ap.add_argument("--models-dir", action="append", default=[], metavar="DIR",
                    help="directory to scan for compatible .gguf/.scoria models (repeatable)")
    ap.add_argument("--web-model", action="append", default=[], metavar="PACK",
                    help="additional compatible model file for the loader (repeatable)")
    ap.add_argument("--cache-dir", default=None, metavar="DIR",
                    help="SSD KV prefix cache directory (forwarded to API server and dashboard)")
    ap.add_argument("--log", default=None, metavar="FILE",
                    help="request log JSONL path (forwarded to API server and dashboard)")
    ap.add_argument("--vision-device", choices=("cpu", "5060m", "cuda", "xtx", "igpu", "npu"), default=default_vision_device,
                    help="vision encoder device (cpu, npu (OpenVINO), igpu, cuda/5060m for Qwen/Glimmer/Nano, or on-demand xtx for Glimmer)")
    ap.add_argument("--open", action="store_true", help="open the WebUI in the default browser once ready")
    ns = ap.parse_args(args)

    api_explicit = ns.api_port is not None
    port_explicit = ns.port is not None
    want_api_port = ns.api_port if api_explicit else default_api_port
    want_port = ns.port if port_explicit else default_port

    api_port = _pick_port(ns.host, want_api_port, api_explicit)
    if (api_port != want_api_port and not ns.models_dir and not ns.web_model
            and not ns.log and not ns.cache_dir and "--vision-device" not in args
            and not any(arg.startswith("--vision-device=") for arg in args)
            and _matching_dashboard(ns.host, want_port, f"http://{_url_host(ns.host)}:{want_api_port}")):
        info = _service_info(ns.host, want_api_port, "/api/scoria/instance")
        if info.get("service") == "scoria-loader" and info.get("host") == ns.host:
            url = f"http://{_url_host(ns.host)}:{want_port}/"
            print(f"Scoria UI is already running at {url}")
            if ns.open:
                webbrowser.open(url)
            return 0
    if api_port is None:
        print(f"scoria ui: port {want_api_port} is already in use (pass --api-port or stop the existing process)", file=sys.stderr)
        return 1
    if api_port != want_api_port:
        print(f"scoria ui: port {want_api_port} is in use, using {api_port}", file=sys.stderr, flush=True)

    port = _pick_port(ns.host, want_port, port_explicit, avoid=(api_port,))
    backend_url = f"http://{_url_host(ns.host)}:{api_port}"
    reuse_ui = (port != want_port and want_port != api_port and not ns.log and not ns.cache_dir
                and _matching_dashboard(ns.host, want_port, backend_url))
    if reuse_ui:
        port = want_port
        print(f"scoria ui: reusing existing Scoria dashboard on port {port}", flush=True)
    if port is None:
        print(f"scoria ui: port {want_port} is already in use (pass --port or stop the existing process)", file=sys.stderr)
        return 1
    if port != want_port:
        print(f"scoria ui: port {want_port} is in use, using {port}", file=sys.stderr, flush=True)

    ns.api_port = api_port
    ns.port = port

    url_host = _url_host(ns.host)
    web_url = f"http://{url_host}:{ns.port}/"
    dash_url = f"http://{url_host}:{ns.port}/dashboard"
    api_url = f"{backend_url}/v1"

    serve_cmd = [
        pick_python(root, need_ml=True), "-u", os.path.join(root, "tools", "serve.py"),
        "--no-model", "--host", ns.host, "--port", str(ns.api_port),
    ]
    for d in ns.models_dir:
        serve_cmd += ["--models-dir", d]
    for wm in ns.web_model:
        serve_cmd += ["--web-model", wm]
    if ns.cache_dir is not None:
        serve_cmd += ["--cache-dir", ns.cache_dir]
    if ns.log is not None:
        serve_cmd += ["--log", ns.log]
    if ns.vision_device is not None:
        serve_cmd += ["--vision-device", ns.vision_device]

    ui_cmd = [
        pick_python(root, need_ml=False), os.path.join(root, "tools", "dashboard.py"),
        "--host", ns.host, "--port", str(ns.port), "--backend", backend_url,
    ]
    if ns.cache_dir is not None:
        ui_cmd += ["--cache-dir", ns.cache_dir]
    if ns.log is not None:
        ui_cmd += ["--log", ns.log]

    stopping = False
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_stop(signum, frame):
        nonlocal stopping
        stopping = True

    serve_proc = None
    ui_proc = None
    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

        serve_proc = subprocess.Popen(serve_cmd)
        if not _wait_port(ns.host, ns.api_port, timeout=15.0, proc=serve_proc):
            if serve_proc.poll() is not None:
                print(f"scoria ui: API server exited early (code {serve_proc.returncode})", file=sys.stderr)
                return serve_proc.returncode or 1
            print(f"scoria ui: timed out waiting for API server on {api_url}", file=sys.stderr)
            return 1

        if not reuse_ui:
            ui_proc = subprocess.Popen(ui_cmd)
            if not _wait_port(ns.host, ns.port, timeout=15.0, proc=ui_proc):
                if ui_proc.poll() is not None:
                    print(f"scoria ui: WebUI server exited early (code {ui_proc.returncode})", file=sys.stderr)
                    return ui_proc.returncode or 1
                print(f"scoria ui: timed out waiting for WebUI server on {web_url}", file=sys.stderr)
                return 1

        print(
            f"\nScoria UI is running:\n"
            f"  WebUI:      {web_url}\n"
            f"  Dashboard:  {dash_url}\n"
            f"  OpenAI API: {api_url}\n"
            + ("Ctrl+C stops only the API. The existing dashboard stays running.\n" if reuse_ui else "Press Ctrl+C to stop.\n"),
            flush=True,
        )
        if ns.open:
            webbrowser.open(web_url)

        while not stopping:
            srv_rc = serve_proc.poll()
            if srv_rc is not None:
                print(f"scoria ui: API server exited unexpectedly (code {srv_rc})", file=sys.stderr)
                return srv_rc or 1
            ui_rc = ui_proc.poll() if ui_proc is not None else None
            if ui_rc is not None:
                print(f"scoria ui: WebUI server exited unexpectedly (code {ui_rc})", file=sys.stderr)
                return ui_rc or 1
            time.sleep(0.2)
        return 0
    finally:
        _stop_proc(ui_proc)
        _stop_proc(serve_proc)
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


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

    if cmd == "ui":
        return _cmd_ui(rest, root=root)

    if cmd == "paths":
        return _cmd_paths(rest, root=root)

    if cmd == "config":
        return _cmd_config(rest)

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
