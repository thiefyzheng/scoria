"""tools/update_check.py against a local bare repository standing in for GitHub (no network)."""

import io
import os
import subprocess
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import update_check as uc  # noqa: E402


def git(repo, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo)] + list(args), check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def commit(repo, msg):
    (repo / "f.txt").write_text(msg)
    git(repo, "add", "f.txt")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """origin (bare), upstream (pushes to origin), local (a clone, like an install)."""
    monkeypatch.delenv("SCORIA_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    origin, up, local = tmp_path / "origin.git", tmp_path / "up", tmp_path / "local"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(up)], check=True)
    git(up, "remote", "add", "origin", str(origin))
    commit(up, "one")
    git(up, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(origin), str(local)], check=True)
    return types.SimpleNamespace(origin=origin, up=up, local=local, cache=tmp_path / "cache")


def test_up_to_date(repos):
    assert uc.check(str(repos.local)) is None


def test_behind_reports_update(repos):
    new = commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    info = uc.check(str(repos.local))
    assert info and info["remote"] == new and info["local"] == git(repos.local, "rev-parse", "HEAD")
    assert new[:7] in uc.notice(info) and "--update" in uc.notice(info)


def test_ahead_is_quiet(repos):
    commit(repos.local, "local work")
    assert uc.check(str(repos.local)) is None


def test_disabled_by_env(repos, monkeypatch):
    commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    monkeypatch.setenv("SCORIA_NO_UPDATE_CHECK", "1")
    assert uc.check(str(repos.local)) is None


def test_cache_avoids_second_lookup(repos, monkeypatch):
    assert uc.check(str(repos.local), now=1000.0) is None
    commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    assert uc.check(str(repos.local), now=1000.0 + 60) is None            # cached: not seen yet
    assert uc.check(str(repos.local), now=1000.0 + uc.TTL_S + 1)          # stale: looked up again


def test_unreachable_remote_is_quiet(repos):
    git(repos.local, "remote", "set-url", "origin", str(repos.local.parent / "missing.git"))
    assert uc.check(str(repos.local)) is None


def test_not_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert uc.check(str(tmp_path)) is None


def test_run_update_pulls(repos):
    new = commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    ran = []

    def fake_run(cmd):
        ran.append(cmd)
        if cmd[0] == "git":
            return subprocess.run(cmd, capture_output=True)
        return types.SimpleNamespace(returncode=0)     # skip the real cmake build

    assert uc.run_update(str(repos.local), run=fake_run, out=io.StringIO()) == 0
    assert git(repos.local, "rev-parse", "HEAD") == new
    assert ran[1][:2] == ["cmake", "--build"]


def test_run_update_stops_on_failure(repos):
    out = io.StringIO()
    rc = uc.run_update(str(repos.local), run=lambda cmd: types.SimpleNamespace(returncode=1), out=out)
    assert rc == 1 and "failed" in out.getvalue()


def test_prompt_declined(repos, monkeypatch):
    commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    out = io.StringIO()
    assert uc.prompt_update(str(repos.local), input_fn=lambda _: "n", out=out) is False
    assert "update is available" in out.getvalue()


def test_prompt_not_a_tty(repos, monkeypatch):
    commit(repos.up, "two")
    git(repos.up, "push", "-q", "origin", "main")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    asked = []
    assert uc.prompt_update(str(repos.local), input_fn=lambda p: asked.append(p) or "y", out=io.StringIO()) is False
    assert asked == []
