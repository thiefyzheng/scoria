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

import packs
import setup
import update_check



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


def check(pack_path, profile, hw, manifest=None, tree=None, state_path=None):
    """The lines to print (empty when the served pack is current and fits). Records the hardware fingerprint.
    manifest: packs.json (tools/packs.py); tree: the published files with their hashes (packs.published())."""
    if update_check.disabled():
        return []
    m = manifest or packs.shipped()
    state_path = state_path or _state_path()
    fp = fingerprint(hw)
    old = _load(state_path).get("fingerprint")
    _save(state_path, {"fingerprint": fp, "seen_at": time.time()})
    changed = hardware_change(old, fp)

    running = os.path.basename(pack_path or "")
    lines = []
    why = packs.weights_update(pack_path, tree) if pack_path else None
    if why:
        lines.append(f"==> A newer {running} is published ({why}). Re-download it with: "
                     + " ".join(setup.build_download_cmd(m.get("repo", setup.DEFAULT_HF_REPO),
                                                         os.path.dirname(os.path.abspath(pack_path)), running)))
    mine = packs.pack(m, running)
    if mine is None:
        return lines   # a custom pack: the user chose it
    rec = setup.recommend(hw, m)
    want_pack, want_prof = rec["pack"], rec["profile"]
    fits = any(packs.matches(t, hw) and (profile is None or t["profile"] == profile) for t in mine.get("targets", []))
    advice = []
    if want_pack != running and rec["generation"] > int(mine.get("generation", 0)):
        if tree is None or want_pack in tree:   # only a published pack
            advice.append(f"==> A better pack for this machine is available: {want_pack} (--profile {want_prof}). "
                          f"{rec['reason']} Get it with: python3 tools/serve.py --setup")
    elif not fits:
        advice.append(f"==> This machine does not fit {running} with --profile {profile or 'default'}: {rec['reason']} "
                      f"Use {want_pack} with --profile {want_prof} (python3 tools/serve.py --setup).")
    elif changed and want_pack == running and profile not in (None, want_prof):
        advice.append(f"==> For this hardware, --profile {want_prof} is recommended with {running} (now: {profile}). "
                      f"{rec['reason']}")
    if advice and changed:
        advice.insert(0, "==> Hardware changed since the last start: " + ", ".join(changed) + ".")
    return advice + lines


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
            lines = check(pack_path, profile, hw, manifest=packs.manifest(), tree=packs.published())
            for line in lines:
                print(line, file=stream or sys.stderr, flush=True)
        except Exception:
            pass

    t = threading.Thread(target=run, name="scoria-pack-check", daemon=True)
    t.start()
    return t
