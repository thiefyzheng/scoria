"""Tell the user when a different pack (or profile) fits their hardware better than the one being served.

At every server start serve.py reads the hardware (before the engine takes its VRAM) and compares the setup wizard's
recommendation (setup.recommend) with the pack and profile it was started with:

- a newer pack generation for this hardware is published (e.g. a g4u5d5 install on a machine that fits the iq5 pack,
  or a machine that got more RAM): an upgrade notice, only if the pack is on Hugging Face;
- the hardware no longer fits what is served (less RAM than the profile needs, or a desktop compositor now using the
  XTX's VRAM): a warning with the pack and profile that fit, whatever their generation;
- the hardware changed since the last start (total RAM, total VRAM, GPU): that line comes first.

Packs scoria does not know (custom conversions) are never second-guessed. The last-seen hardware and the Hugging Face
file list (refreshed once a day) are kept in $XDG_CACHE_HOME/scoria/. SCORIA_NO_UPDATE_CHECK=1 turns this off too.
"""

import json
import os
import sys
import time
import urllib.request

import setup
import update_check

# Newer generation = better quality for the hardware it targets. Same-generation packs are alternatives for different
# hardware (a fallback is not an upgrade).
PACK_GEN = {setup.PACK_Q5: 1, setup.PACK_Q4: 1, setup.PACK_IQ5: 2}
HF_TTL_S = 24 * 3600


def _state_path():
    return os.path.join(os.path.dirname(update_check.cache_path()), "hardware.json")


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def fingerprint(hw):
    """What identifies the machine's configuration: totals, not what is free right now."""
    r = lambda v: None if v is None else round(float(v))
    return {"ram_gib": r(hw.get("ram_gib")), "vram_total_gib": r(hw.get("vram_total_gib")), "gpu": hw.get("gpu_card")}


def hardware_change(old, new):
    """A readable list of what changed between two fingerprints (empty when nothing did or nothing was known)."""
    if not old:
        return []
    names = {"ram_gib": "RAM", "vram_total_gib": "VRAM", "gpu": "GPU"}
    out = []
    for k, label in names.items():
        a, b = old.get(k), new.get(k)
        if a is not None and b is not None and a != b:
            unit = " GiB" if k != "gpu" else ""
            out.append(f"{label} {a}{unit} -> {b}{unit}")
    return out


def compute_vram_gib(card, sys_root="/sys"):
    """VRAM that ROCm compute processes (another scoria engine, a benchmark, PyTorch) hold on `card`, from the KFD's
    per-process accounting. That memory is not the machine's: a desktop compositor never appears there."""
    import glob
    try:
        minors = [int(os.path.basename(d)[len("renderD"):])
                  for d in glob.glob(os.path.join(sys_root, "class/drm", card, "device/drm/renderD*"))]
    except (OSError, ValueError):
        return 0.0
    gpu_ids = []
    for node in glob.glob(os.path.join(sys_root, "class/kfd/kfd/topology/nodes/*")):
        try:
            props = dict(l.split()[:2] for l in open(os.path.join(node, "properties")) if len(l.split()) >= 2)
            if int(props.get("drm_render_minor", -1)) in minors:
                gpu_ids.append(open(os.path.join(node, "gpu_id")).read().strip())
        except (OSError, ValueError):
            continue
    held = 0
    for gid in gpu_ids:
        for f in glob.glob(os.path.join(sys_root, "class/kfd/kfd/proc/*/vram_" + gid)):
            try:
                held += int(open(f).read().strip())
            except (OSError, ValueError):
                pass   # another user's process: not readable
    return held / 1024.0 ** 3


def machine_hardware(hw, sys_root="/sys"):
    """hw with the VRAM that compute processes hold counted as free (what the machine leaves to scoria)."""
    if hw is None or hw.get("vram_free_gib") is None or not hw.get("gpu_card"):
        return hw
    held = compute_vram_gib(hw["gpu_card"], sys_root)
    total = hw.get("vram_total_gib") or 0.0
    return dict(hw, vram_free_gib=min(total, hw["vram_free_gib"] + held), vram_compute_held_gib=held)


def hf_files(repo=setup.DEFAULT_HF_REPO, now=None, fetch=None):
    """The file names of the Hugging Face repo (cached a day); None if unknown."""
    now = time.time() if now is None else now
    path = os.path.join(os.path.dirname(update_check.cache_path()), "hf-files.json")
    c = _load(path)
    if c.get("repo") == repo and c.get("files") and now - c.get("checked_at", 0) < HF_TTL_S:
        return set(c["files"])
    try:
        if fetch:
            files = fetch(repo)
        else:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=5) as r:
                files = [s["rfilename"] for s in json.load(r).get("siblings", [])]
    except Exception:
        return None
    _save(path, {"repo": repo, "files": files, "checked_at": now})
    return set(files)


def check(pack_path, profile, hw, files=None, state_path=None):
    """The lines to print (empty when the served pack and profile fit). Records the hardware fingerprint."""
    if update_check.disabled():
        return []
    state_path = state_path or _state_path()
    fp = fingerprint(hw)
    old = _load(state_path).get("fingerprint")
    _save(state_path, {"fingerprint": fp, "seen_at": time.time()})
    changed = hardware_change(old, fp)

    running = os.path.basename(pack_path or "")
    if running not in PACK_GEN:
        return []   # a custom pack: the user chose it
    rec = setup.recommend(hw)
    want_pack, want_prof = rec["pack"], rec["profile"]
    if want_pack == running and (profile or want_prof) == want_prof:
        return []

    lines = []
    if changed:
        lines.append("==> Hardware changed since the last start: " + ", ".join(changed) + ".")
    gen_up = PACK_GEN.get(want_pack, 0) > PACK_GEN[running]
    hw_needs = want_prof in ("ram32", "desktop")   # the recommendation is a fit requirement, not a preference
    if want_pack != running and gen_up:
        if files is not None and want_pack not in files:
            return lines   # not published (yet)
        lines.append(f"==> A better pack for this machine is available: {want_pack} (--profile {want_prof}). "
                     f"{rec['reason']} Get it with: python3 tools/serve.py --setup")
    elif hw_needs and (want_pack != running or profile != want_prof):
        lines.append(f"==> This machine no longer fits --profile {profile or 'default'} with {running}: {rec['reason']} "
                     f"Use {want_pack} with --profile {want_prof} (python3 tools/serve.py --setup).")
    elif changed and profile != want_prof and want_pack == running:
        lines.append(f"==> For this hardware, --profile {want_prof} is recommended with {running} (now: "
                     f"{profile or 'default'}). {rec['reason']}")
    return lines


def read_hardware():
    """setup.detect_hardware with compute processes' VRAM counted as free; call it before the engine starts."""
    try:
        return machine_hardware(setup.detect_hardware())
    except Exception:
        return None


def notify_async(pack_path, profile, hw, stream=None):
    """serve.py: the Hugging Face lookup and the notice in the background. Never raises, never blocks."""
    import threading

    def run():
        try:
            if hw is None:
                return
            lines = check(pack_path, profile, hw, files=hf_files())
            for line in lines:
                print(line, file=stream or sys.stderr, flush=True)
        except Exception:
            pass

    t = threading.Thread(target=run, name="scoria-pack-check", daemon=True)
    t.start()
    return t
