"""Tell the user when a newer scoria is on GitHub.

scoria is installed as a git checkout (site/install.sh), so "the version" is the checked-out commit. The check asks
the remote for its main branch head with `git ls-remote` (no GitHub API, no rate limit, no credentials prompt), at
most once a day (cached in $XDG_CACHE_HOME/scoria/update-check.json), and reports an update only when that commit is
not already contained in HEAD: a local checkout that is ahead of main, or a development branch built on it, stays quiet.

serve.py prints a one-line notice from a background thread (it never delays the server); the setup wizard, which
runs at a terminal, offers to update in place. SCORIA_NO_UPDATE_CHECK=1 turns every check off.
"""

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REMOTE = "https://github.com/thiefyzheng/scoria.git"
BRANCH = "main"
TTL_S = 24 * 3600
TIMEOUT_S = 5.0


def _git(args, repo=ROOT, timeout=TIMEOUT_S):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="true", LC_ALL="C")
    r = subprocess.run(["git", "-C", repo] + args, capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout.strip()


def disabled():
    return os.environ.get("SCORIA_NO_UPDATE_CHECK", "").strip() not in ("", "0")


def cache_path():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "scoria", "update-check.json")


def _load_cache(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError:
        pass


def remote_url(repo=ROOT):
    rc, out = _git(["config", "--get", "remote.origin.url"], repo)
    return out if rc == 0 and out else DEFAULT_REMOTE


def remote_head(repo=ROOT, now=None, ttl=TTL_S, cache=None):
    """The remote main's commit, from the cache when it is fresh, else from `git ls-remote`; None if unknown."""
    now = time.time() if now is None else now
    cache = cache or cache_path()
    url = remote_url(repo)
    c = _load_cache(cache)
    if c.get("url") == url and c.get("sha") and now - c.get("checked_at", 0) < ttl:
        return c["sha"]
    try:
        rc, out = _git(["ls-remote", url, f"refs/heads/{BRANCH}"], repo)
    except (OSError, subprocess.TimeoutExpired):
        return None
    sha = out.split()[0] if rc == 0 and out else None
    if sha:
        _save_cache(cache, {"url": url, "sha": sha, "checked_at": now})
    return sha


def check(repo=ROOT, **kw):
    """None when up to date, disabled or unknown; else a dict with the local and remote commits."""
    if disabled():
        return None
    try:
        rc, local = _git(["rev-parse", "HEAD"], repo)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if rc != 0 or not local:
        return None   # not a git checkout (a tarball, a package): nothing to compare
    remote = remote_head(repo, **kw)
    if not remote or remote == local:
        return None
    try:
        rc, _ = _git(["merge-base", "--is-ancestor", remote, "HEAD"], repo)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if rc == 0:
        return None   # the remote commit is already in HEAD: up to date or ahead
    # rc 1: not an ancestor; rc 128: the commit is not here yet (not fetched). Both mean newer code exists.
    return {"local": local, "remote": remote, "repo": repo}


def notice(info):
    repo = info["repo"]
    return (f"==> A scoria update is available ({info['local'][:7]} -> {info['remote'][:7]} on {BRANCH}). "
            f"Update: python3 {os.path.join(repo, 'tools', 'serve.py')} --update  "
            f"(or re-run the installer). Silence: SCORIA_NO_UPDATE_CHECK=1")


def notify_async(stream=None):
    """serve.py: check in the background and print one line if an update exists. Never raises, never blocks."""
    import threading

    def run():
        try:
            info = check()
            if info:
                print(notice(info), file=stream or sys.stderr, flush=True)
        except Exception:
            pass

    t = threading.Thread(target=run, name="scoria-update-check", daemon=True)
    t.start()
    return t


def update_commands(repo=ROOT):
    """The installer's steps for an existing checkout: pull, rebuild, refresh the Python deps."""
    cmds = [["git", "-C", repo, "pull", "--ff-only"],
            ["cmake", "--build", os.path.join(repo, "build"), "-j"]]
    pip = os.path.join(repo, ".venv", "bin", "pip")
    if os.path.exists(pip):
        cmds.append([pip, "install", "--quiet", "-r", os.path.join(repo, "requirements.txt")])
    return cmds


def run_update(repo=ROOT, run=subprocess.run, out=None):
    out = out or sys.stdout
    for cmd in update_commands(repo):
        print("==> " + " ".join(cmd), file=out, flush=True)
        if run(cmd).returncode != 0:
            print("Update failed at this step; the checkout is unchanged past it. Fix it and re-run "
                  "`serve.py --update`, or re-run the installer.", file=out, flush=True)
            return 1
    print("==> scoria updated. Restart the server to use it (systemctl --user restart scoria-serve, if you use the unit).",
          file=out, flush=True)
    return 0


def prompt_update(repo=ROOT, input_fn=input, out=None, **kw):
    """The setup wizard: if an update exists and we are at a terminal, offer to apply it. Returns True if updated."""
    out = out or sys.stdout
    info = check(repo, **kw)
    if not info:
        return False
    print(notice(info), file=out, flush=True)
    if not sys.stdin.isatty():
        return False
    try:
        reply = input_fn("Update scoria now? [y/N] ").strip().lower()
    except EOFError:
        return False
    return reply in ("y", "yes") and run_update(repo, out=out) == 0
