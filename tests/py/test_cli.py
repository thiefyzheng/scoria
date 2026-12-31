"""Unit tests for the unified scoria CLI (tools/cli.py and bin/scoria)."""
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

TOOLS_DIR = str(Path(__file__).resolve().parents[2] / "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import cli  # noqa: E402


def _make_exec(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_pick_python_precedence(monkeypatch, tmp_path):
    root = tmp_path / "scoria"
    root.mkdir()
    monkeypatch.delenv("SCORIA_PYTHON", raising=False)
    assert cli.pick_python(str(root), need_ml=True) == sys.executable

    sib = _make_exec(tmp_path / "venv-conv" / "bin" / "python")
    assert cli.pick_python(str(root), need_ml=False) == sys.executable
    assert cli.pick_python(str(root), need_ml=True) == str(sib)

    venv = _make_exec(root / ".venv" / "bin" / "python")
    assert cli.pick_python(str(root), need_ml=False) == str(venv)
    assert cli.pick_python(str(root), need_ml=True) == str(venv)

    monkeypatch.setenv("SCORIA_PYTHON", "/custom/python")
    assert cli.pick_python(str(root), need_ml=True) == "/custom/python"


@pytest.mark.parametrize("sub,extra,expected_tail", [
    ("serve", ["model.gguf", "--ctx", "1048576"], ["-u", "tools/serve.py", "model.gguf", "--ctx", "1048576"]),
    ("dashboard", ["--port", "8095"], ["tools/dashboard.py", "--port", "8095"]),
    ("chat", ["--port", "8096"], ["tools/chat_ui.py", "--port", "8096"]),
    ("setup", ["--dry-run"], ["tools/setup.py", "--dry-run"]),
    ("update", [], ["tools/serve.py", "--update"]),
    ("convert", ["--profile", "iq5"], ["convert/convert.py", "--profile", "iq5"]),
])
def test_dispatch_python_subcommands(monkeypatch, tmp_path, sub, extra, expected_tail):
    root = tmp_path / "scoria"
    root.mkdir()
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")
    calls = []
    rc = cli.main([sub, *extra], root=str(root), exec_fn=lambda prog, argv: calls.append((prog, argv)))
    assert rc == 0 and len(calls) == 1
    prog, argv = calls[0]
    assert prog == "/usr/bin/python3" and argv[0] == "/usr/bin/python3"
    tail = [os.path.relpath(x, str(root)) if x.startswith(str(root)) else x for x in argv[1:]]
    assert tail == expected_tail


def test_dispatch_native_binaries_and_help(tmp_path, capsys):
    root = tmp_path / "scoria"
    root.mkdir()
    calls = []
    assert cli.main(["run", "--ids", "1,2"], root=str(root), exec_fn=lambda p, a: calls.append((p, a))) == 1
    assert "scoria build" in capsys.readouterr().err
    assert not calls

    run_bin = _make_exec(root / "build" / "scoria-run")
    info_bin = _make_exec(root / "build" / "scoria-info")

    assert cli.main(["run", "--gen", "8"], root=str(root), exec_fn=lambda p, a: calls.append((p, a))) == 0
    assert calls[-1] == (str(run_bin), [str(run_bin), "--gen", "8"])

    assert cli.main(["info", "pack.scoria"], root=str(root), exec_fn=lambda p, a: calls.append((p, a))) == 0
    assert calls[-1] == (str(info_bin), [str(info_bin), "pack.scoria"])

    assert cli.main(["help", "serve"], root=str(root), exec_fn=lambda p, a: calls.append((p, a))) == 0
    assert calls[-1][1][-2:] == ["serve.py", "--help"] or calls[-1][1][-1] == "--help"


def test_build_command(monkeypatch, tmp_path):
    ran = []

    def fake_run(cmd, **kw):
        ran.append(cmd)
        m = MagicMock()
        m.returncode = 0
        return m

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.main(["build"], root=str(tmp_path)) == 0
    assert ran[0] == ["cmake", "-S", str(tmp_path), "-B", str(tmp_path / "build"), "-DCMAKE_HIP_ARCHITECTURES=gfx1100"]
    assert ran[1] == ["cmake", "--build", str(tmp_path / "build"), "-j"]

    ran.clear()
    assert cli.main(["build", "--cuda", "--igpu", "-j", "8", "--arch", "gfx1101"], root=str(tmp_path)) == 0
    assert "-DSCORIA_VULKAN_VISION=ON" in ran[0]
    assert "-DSCORIA_CUDA=ON" in ran[0] and "-DCMAKE_HIP_ARCHITECTURES=gfx1101" in ran[0]
    assert ran[1] == ["cmake", "--build", str(tmp_path / "build"), "-j", "8"]


def test_status_online_vision_json_and_offline(monkeypatch, capsys):
    def fake_urlopen(url, timeout=3.0):
        class Resp:
            def __init__(self, data):
                self._buf = io.BytesIO(json.dumps(data).encode())

            def read(self):
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        if url.endswith("/health"):
            return Resp(state["health"])
        return Resp({"data": [{"id": "muse-glimmer-1.5-30b"}]})

    state = {"health": {"status": "ok", "loaded": True, "phase": "idle", "ctx": 1048576, "idle_s": 12.0, "last_load_s": 11.8}}
    monkeypatch.setattr(cli.urllib.request, "urlopen", fake_urlopen)

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "scoria online" in out and "muse-glimmer-1.5-30b" in out and "1,048,576 tok" in out and "idle:" in out

    state["health"] = {"status": "ok", "loaded": True, "phase": "vision", "phase_detail": {"images": 4, "done": 2}, "idle_s": 0.0}
    assert cli.main(["status", "--url", "http://127.0.0.1:9999"]) == 0
    out = capsys.readouterr().out
    assert "vision (2/4 img)" in out and "idle:" not in out

    assert cli.main(["status", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["online"] is True and data["model"] == "muse-glimmer-1.5-30b"

    def fail_open(url, timeout=3.0):
        raise OSError("connection refused")

    monkeypatch.setattr(cli.urllib.request, "urlopen", fail_open)
    assert cli.main(["status"]) == 1
    assert "scoria offline" in capsys.readouterr().out


def test_version_help_and_unknown(capsys):
    assert cli.main(["--version"]) == 0
    assert f"scoria {cli.VERSION}" in capsys.readouterr().out
    assert cli.main(["version"]) == 0
    assert f"scoria {cli.VERSION}" in capsys.readouterr().out
    assert cli.main([]) == 0
    assert "Commands:" in capsys.readouterr().out
    assert cli.main(["--help"]) == 0
    assert "Commands:" in capsys.readouterr().out
    assert cli.main(["nope"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_bin_scoria_via_symlink(tmp_path):
    launcher = Path(__file__).resolve().parents[2] / "bin" / "scoria"
    assert os.access(launcher, os.X_OK)
    link = tmp_path / "scoria"
    link.symlink_to(launcher)
    r = subprocess.run([str(link), "--version"], capture_output=True, text=True, check=True)
    assert r.stdout.startswith(f"scoria {cli.VERSION}")


class _FakeProc:
    def __init__(self, cmd, exit_after=None, returncode=0):
        self.cmd = cmd
        self.exit_after = exit_after
        self._polls = 0
        self.returncode = None
        self._target_rc = returncode
        self.terminated = False
        self.killed = False

    def poll(self):
        if self.terminated or self.killed:
            if self.returncode is None:
                self.returncode = -15 if self.terminated else -9
            return self.returncode
        self._polls += 1
        if self.exit_after is not None and self._polls >= self.exit_after:
            self.returncode = self._target_rc
            return self.returncode
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = -15 if self.terminated else -9
        return self.returncode


def test_ui_command_starts_children_prints_banner_and_opens_browser(monkeypatch, tmp_path, capsys):
    root = tmp_path / "scoria"
    root.mkdir()
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")

    procs = []

    def fake_popen(cmd):
        p = _FakeProc(cmd)
        procs.append(p)
        return p

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: True)

    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url))

    # Stop cleanly on first sleep inside the watch loop by triggering SIGINT handler
    def fake_sleep(_sec):
        cli.signal.getsignal(cli.signal.SIGINT)(cli.signal.SIGINT, None)

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)

    rc = cli.main([
        "ui", "--port", "9095", "--api-port", "9090", "--host", "127.0.0.1",
        "--models-dir", "/m1", "--models-dir", "/m2",
        "--web-model", "/m3/extra.gguf", "--open",
    ], root=str(root))
    assert rc == 0
    assert len(procs) == 2

    serve_cmd, ui_cmd = procs[0].cmd, procs[1].cmd
    assert serve_cmd[:6] == ["/usr/bin/python3", "-u", str(root / "tools" / "serve.py"), "--no-model", "--host", "127.0.0.1"]
    assert serve_cmd[serve_cmd.index("--port") + 1] == "9090"
    assert "/m1" in serve_cmd and "/m2" in serve_cmd and "/m3/extra.gguf" in serve_cmd
    assert ui_cmd == [
        "/usr/bin/python3", str(root / "tools" / "dashboard.py"),
        "--host", "127.0.0.1", "--port", "9095", "--backend", "http://127.0.0.1:9090",
    ]

    out = capsys.readouterr().out
    assert "WebUI:      http://127.0.0.1:9095/" in out
    assert "Dashboard:  http://127.0.0.1:9095/dashboard" in out
    assert "OpenAI API: http://127.0.0.1:9090/v1" in out
    assert opened == ["http://127.0.0.1:9095/"]
    assert procs[0].terminated and procs[1].terminated


def test_ui_command_no_open_and_unexpected_exit_cleans_up(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_port_available", lambda host, port: True)
    root = tmp_path / "scoria"
    root.mkdir()
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")

    procs = []

    def fake_popen(cmd):
        # First child (serve) stays alive; second child (dashboard) exits unexpectedly on first poll
        exit_after = 1 if "dashboard.py" in cmd[1] else None
        p = _FakeProc(cmd, exit_after=exit_after, returncode=3)
        procs.append(p)
        return p

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: True)
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url))

    rc = cli.main(["ui"], root=str(root))
    assert rc == 3
    assert not opened
    assert procs[0].terminated
    assert "exited unexpectedly" in capsys.readouterr().err


def test_ui_command_usage_and_early_exit(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_port_available", lambda host, port: True)
    assert "ui [args...]" in cli.USAGE
    root = tmp_path / "scoria"
    root.mkdir()
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")

    p = _FakeProc([], exit_after=1, returncode=2)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: p)
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: False)

    rc = cli.main(["ui"], root=str(root))
    assert rc == 2
    assert "exited early" in capsys.readouterr().err


def test_ui_command_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["help", "ui"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--api-port" in out and "--models-dir" in out and "--open" in out


def test_paths_and_config_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SCORIA_MODELS_DIR", raising=False)
    monkeypatch.delenv("SCORIA_LOG", raising=False)
    monkeypatch.delenv("SCORIA_CACHE_DIR", raising=False)

    mdir = tmp_path / "my-models"
    kvdir = tmp_path / "my-kv"
    assert cli.main([
        "config", "--add-models-dir", str(mdir), "--cache-dir", str(kvdir),
        "--port", "9100", "--api-port", "9101", "--host", "0.0.0.0",
    ]) == 0
    capsys.readouterr()

    assert cli.main(["paths", "--json"], root=str(tmp_path / "repo")) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["config"] == str(tmp_path / "cfg" / "scoria" / "config.json")
    assert info["log"] == str(tmp_path / "state" / "scoria" / "serve-log.jsonl")
    assert info["kvcache"] == str(kvdir)
    assert info["kvcache_configured"] is True
    assert str(mdir) in info["models_dirs"]

    assert cli.main(["config", "--remove-models-dir", str(mdir), "--clear-cache-dir"]) == 0
    out = capsys.readouterr().out
    cfg = json.loads("\n".join(line for line in out.splitlines() if not line.startswith("#")))
    assert cfg["models_dirs"] == []
    assert "cache_dir" not in cfg


def test_ui_command_uses_config_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    assert cli.main(["config", "--port", "9295", "--api-port", "9290", "--host", "0.0.0.0"]) == 0

    procs = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: (procs.append(_FakeProc(cmd)), procs[-1])[1])
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: True)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: cli.signal.getsignal(cli.signal.SIGINT)(cli.signal.SIGINT, None))

    rc = cli.main(["ui"], root=str(tmp_path / "repo"))
    assert rc == 0
    assert procs[0].cmd[procs[0].cmd.index("--port") + 1] == "9290"
    assert procs[0].cmd[procs[0].cmd.index("--host") + 1] == "0.0.0.0"
    assert procs[1].cmd[procs[1].cmd.index("--port") + 1] == "9295"
    assert procs[1].cmd[procs[1].cmd.index("--backend") + 1] == "http://127.0.0.1:9290"


def test_ui_port_fallback_and_explicit_busy_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    busy = {8095}
    monkeypatch.setattr(cli, "_port_available", lambda host, port: port not in busy)

    procs = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: (procs.append(_FakeProc(cmd)), procs[-1])[1])
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: True)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: cli.signal.getsignal(cli.signal.SIGINT)(cli.signal.SIGINT, None))

    monkeypatch.setattr(cli, "_matching_dashboard", lambda *args: False)
    # Default port busy -> auto-picks 8096
    assert cli.main(["ui"], root=str(tmp_path / "repo")) == 0
    assert procs[1].cmd[procs[1].cmd.index("--port") + 1] == "8096"
    assert "using 8096" in capsys.readouterr().err

    # Explicit port busy -> clean error without spawning children
    procs.clear()
    assert cli.main(["ui", "--port", "8095"], root=str(tmp_path / "repo")) == 1
    assert procs == []
    assert "already in use" in capsys.readouterr().err


    # An independently managed dashboard targeting our API stays running.
    monkeypatch.setattr(cli, "_matching_dashboard",
                        lambda host, port, backend: port == 8095 and backend == "http://127.0.0.1:8090")
    assert cli.main(["ui"], root=str(tmp_path / "repo")) == 0
    assert len(procs) == 1 and any(x.endswith("serve.py") for x in procs[0].cmd)
    assert "reusing existing Scoria dashboard" in capsys.readouterr().out


def test_ui_and_config_vision_device(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("SCORIA_PYTHON", "/usr/bin/python3")
    monkeypatch.delenv("SCORIA_CONFIG_DIR", raising=False)
    monkeypatch.setattr(cli, "_port_available", lambda host, port: True)

    assert cli.main(["config", "--vision-device", "5060m"]) == 0

    procs = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: (procs.append(_FakeProc(cmd)), procs[-1])[1])
    monkeypatch.setattr(cli, "_wait_port", lambda host, port, timeout=15.0, proc=None: True)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: cli.signal.getsignal(cli.signal.SIGINT)(cli.signal.SIGINT, None))

    assert cli.main(["ui"], root=str(tmp_path / "repo")) == 0
    assert procs[0].cmd[procs[0].cmd.index("--vision-device") + 1] == "5060m"

    procs.clear()
    assert cli.main(["ui", "--vision-device", "cpu"], root=str(tmp_path / "repo")) == 0
    assert procs[0].cmd[procs[0].cmd.index("--vision-device") + 1] == "cpu"


def test_ui_reuses_running_pair(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli.paths, "load_config", lambda: {})
    monkeypatch.setattr(cli, "_port_available", lambda host, port: port not in (8090, 8095))
    monkeypatch.setattr(cli, "_matching_dashboard", lambda host, port, backend: port == 8095)
    monkeypatch.setattr(cli, "_service_info", lambda host, port, path: {"service": "scoria-loader", "host": host})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: pytest.fail("duplicate server"))
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    assert cli.main(["ui", "--open"], root=str(tmp_path)) == 0
    assert opened == ["http://127.0.0.1:8095/"]
    assert "already running" in capsys.readouterr().out
