"""The pack manifest (tools/packs.json, and its live copy in the Hugging Face repo): which pack and profile fit which
hardware, and whether the pack file a user has is the one currently published.

- manifest(): the Hugging Face copy when reachable (cached a day), else the shipped one. A new pack, or a new hardware
  target, reaches every install by updating packs.json on Hugging Face; no code release is needed.
- recommend(hw): the newest-generation pack whose target matches the machine (bounds in the manifest).
- published(): size and SHA-256 of every file in the repo, from the Hugging Face API (cached a day).
- local_sha256(pack_path): the hash `hf download --local-dir` recorded for a downloaded file (no 48 GB hashing).
"""

import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED = os.path.join(HERE, "packs.json")
TTL_S = 24 * 3600
HF = "https://huggingface.co"


def _cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "scoria")


def _cached(name, now, fetch):
    """fetch() at most once a day; the last good value when it fails; None if there never was one."""
    path = os.path.join(_cache_dir(), name)
    try:
        with open(path) as f:
            c = json.load(f)
    except (OSError, ValueError):
        c = {}
    if c.get("value") is not None and now - c.get("checked_at", 0) < TTL_S:
        return c["value"]
    try:
        v = fetch()
    except Exception:
        return c.get("value")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump({"value": v, "checked_at": now}, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass
    return v


def _get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def shipped():
    with open(SHIPPED) as f:
        return json.load(f)


def valid(m):
    return isinstance(m, dict) and m.get("schema") == 1 and isinstance(m.get("packs"), list) and all(
        isinstance(p, dict) and isinstance(p.get("file"), str) and isinstance(p.get("targets", []), list)
        for p in m["packs"])


def manifest(online=True, now=None, fetch=None):
    """The live manifest from Hugging Face, else the shipped one (also when the live one is malformed)."""
    base = shipped()
    if not online or os.environ.get("SCORIA_NO_UPDATE_CHECK", "").strip() not in ("", "0"):
        return base
    repo = base.get("repo")
    now = time.time() if now is None else now
    m = _cached("packs-manifest.json", now,
                fetch or (lambda: _get_json(f"{HF}/{repo}/resolve/main/packs.json")))
    return m if valid(m) else base


def pack(m, name):
    return next((p for p in m["packs"] if p["file"] == name), None)


def _ok(v, lo, hi):
    if v is None:
        return True
    return (lo is None or v >= lo) and (hi is None or v < hi)


def matches(t, hw):
    return (_ok(hw.get("ram_gib"), t.get("ram_gib_min"), t.get("ram_gib_max")) and
            _ok(hw.get("vram_free_gib"), t.get("vram_free_gib_min"), t.get("vram_free_gib_max")) and
            _ok(hw.get("vram_total_gib"), t.get("vram_total_gib_min"), t.get("vram_total_gib_max")))


def recommend(hw, m=None):
    """{pack, profile, reason, target, generation} for the machine, or None when no target matches."""
    m = m or shipped()
    best = None
    for i, p in enumerate(m["packs"]):
        if p.get("status") == "deprecated":
            continue
        for j, t in enumerate(p.get("targets", [])):
            if not matches(t, hw):
                continue
            key = (-int(p.get("generation", 0)), i, j)
            if best is None or key < best[0]:
                best = (key, p, t)
    if best is None:
        return None
    _, p, t = best
    return {"pack": p["file"], "profile": t["profile"], "reason": t.get("reason", t.get("name", "")),
            "target": t.get("name", ""), "generation": int(p.get("generation", 0))}


def published(repo=None, now=None, fetch=None):
    """{path: {"size": int, "sha256": str or None}} of the Hugging Face repo, or None when unknown."""
    repo = repo or shipped()["repo"]
    now = time.time() if now is None else now

    def get():
        tree = fetch(repo) if fetch else _get_json(f"{HF}/api/models/{repo}/tree/main")
        return {e["path"]: {"size": e.get("size"), "sha256": (e.get("lfs") or {}).get("oid")}
                for e in tree if e.get("type", "file") == "file"}
    return _cached(f"hf-tree-{repo.replace('/', '--')}.json", now, get)


def local_sha256(pack_path):
    """The SHA-256 `hf download --local-dir` recorded for the file (its metadata: commit, etag, time), or None."""
    meta = os.path.join(os.path.dirname(os.path.abspath(pack_path)), ".cache", "huggingface", "download",
                        os.path.basename(pack_path) + ".metadata")
    try:
        with open(meta) as f:
            lines = f.read().split("\n")
    except OSError:
        return None
    etag = lines[1].strip().strip('"') if len(lines) > 1 else ""
    return etag if len(etag) == 64 and all(c in "0123456789abcdef" for c in etag) else None


def weights_update(pack_path, tree):
    """None when the local pack is the published one (or that cannot be told); else why it differs."""
    if tree is None:
        return None
    name = os.path.basename(pack_path)
    pub = tree.get(name)
    if not pub:
        return None   # not a published file (a custom pack, or it was removed)
    mine = local_sha256(pack_path)
    if mine and pub.get("sha256"):
        return None if mine == pub["sha256"] else f"the published file changed (sha256 {mine[:12]} -> {pub['sha256'][:12]})"
    try:
        size = os.path.getsize(pack_path)
    except OSError:
        return None
    if pub.get("size") and size != pub["size"]:
        return f"the published file has a different size ({size:,} -> {pub['size']:,} bytes)"
    return None
