#!/usr/bin/env python3
"""Hardware-scanning setup wizard for scoria.

Scans host RAM, GPU VRAM, and free disk space, recommends the best prebuilt
.scoria pack and --profile preset, prints the exact download and launch
commands, and optionally downloads the chosen pack + tokenizer/config files
from Hugging Face.

Pure Python stdlib (zero external dependencies).
"""
import argparse
import glob
import json
import math
import os
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import packs  # noqa: E402  (tools/packs.py: the pack manifest)
import paths  # noqa: E402  (tools/paths.py: XDG directories)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_HF_REPO = "thiefyzheng/Qwen4-35B-A3B-scoria"


def default_dir():
    return os.path.join(paths.models_dir(), "Qwen4-35B-A3B-scoria")


DEFAULT_DIR = default_dir()

PACK_IQ5 = "qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria"   # default
PACK_Q5 = "qwen4-35b-a3b-g5u5d5-i8g64.scoria"   # deprecated (archival): PACK_IQ5 is better at the same speed
PACK_Q4 = "qwen4-35b-a3b-g4u5d5-i8g64.scoria"

SUPPORT_FILES = (
    "LICENSE",
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "preprocessor_config.json",
    "processor_config.json",
    "qwen4_detector.py",
    "video_preprocessor_config.json",
)

# Exact .scoria pack sizes in bytes (as published on Hugging Face). The support files
# (tokenizer/config) add only a few MB on top.
PACK_SIZE_BYTES = {p["file"]: p["size"] for p in packs.shipped()["packs"] if p.get("size")}   # from tools/packs.json
DISK_HEADROOM_GIB = 5.0        # temp files during download + slack
MIN_DISK_GIB = 50.0            # free space recommended for the default iq5 pack
RAM_THRESHOLD_GIB = 44.0
VRAM_DESKTOP_THRESHOLD_GIB = 22.8


def pack_size_gb(pack):
    """Approximate download size of `pack` in decimal GB (None if unknown)."""
    size = PACK_SIZE_BYTES.get(pack)
    return size / 1e9 if size is not None else None


def min_disk_gib(pack):
    """Recommended free disk space (GiB) before downloading `pack`."""
    size = PACK_SIZE_BYTES.get(pack)
    if size is None:
        return MIN_DISK_GIB
    return float(math.ceil(size / (1024.0 ** 3) + DISK_HEADROOM_GIB))


def _fmt_download_size(pack):
    gb = pack_size_gb(pack)
    return f"~{gb:.0f} GB" if gb is not None else "size unknown"


def find_hf_cli():
    """Locate the Hugging Face CLI.

    Looks next to the running interpreter first (e.g. .venv/bin when launched as
    .venv/bin/python without the venv activated), then falls back to PATH.
    """
    bin_dir = os.path.dirname(sys.executable) if sys.executable else ""
    names = ("hf", "huggingface-cli")
    if bin_dir:
        for name in names:
            cand = os.path.join(bin_dir, name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _read_ram_gib(meminfo_path=None):
    # SCORIA_MEMINFO: another meminfo file (tests/container simulates a machine with less RAM)
    meminfo_path = meminfo_path or os.environ.get("SCORIA_MEMINFO") or "/proc/meminfo"
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        pass
    return None


def _disk_free_gib(target_dir):
    path = os.path.abspath(target_dir)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    try:
        return shutil.disk_usage(path).free / (1024.0 ** 3)
    except OSError:
        return None


def _detect_vram_sysfs(pattern="/sys/class/drm/card*/device/mem_info_vram_total"):
    best = None
    for total_path in sorted(glob.glob(pattern)):
        try:
            with open(total_path, "r", encoding="utf-8") as f:
                total_b = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if total_b <= 0:
            continue
        used_path = os.path.join(os.path.dirname(total_path), "mem_info_vram_used")
        used_b = None
        try:
            with open(used_path, "r", encoding="utf-8") as f:
                used_b = int(f.read().strip())
        except (OSError, ValueError):
            pass
        card = os.path.basename(os.path.dirname(os.path.dirname(total_path)))
        if best is None or total_b > best[0]:
            best = (total_b, used_b, card)
    if best is None:
        return None
    total_b, used_b, card = best
    gib = 1024.0 ** 3
    total_gib = total_b / gib
    used_gib = (used_b / gib) if used_b is not None else None
    free_gib = (max(0, total_b - used_b) / gib) if used_b is not None else None
    return {
        "vram_total_gib": total_gib,
        "vram_used_gib": used_gib,
        "vram_free_gib": free_gib,
        "gpu_card": card,
        "vram_source": "sysfs",
    }


def _detect_vram_rocm_smi():
    smi = shutil.which("rocm-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    best = None
    for card, info in data.items():
        if not isinstance(info, dict):
            continue
        total_b = None
        used_b = None
        for k, v in info.items():
            kl = k.lower()
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if "vram total memory" in kl and "used" not in kl:
                total_b = num * (1024.0 ** 2) if "(mib)" in kl or "(mb)" in kl else num
            elif "vram total used memory" in kl or ("vram" in kl and "used" in kl):
                used_b = num * (1024.0 ** 2) if "(mib)" in kl or "(mb)" in kl else num
        if total_b and total_b > 0 and (best is None or total_b > best[0]):
            best = (total_b, used_b, card)
    if best is None:
        return None
    total_b, used_b, card = best
    gib = 1024.0 ** 3
    total_gib = total_b / gib
    used_gib = (used_b / gib) if used_b is not None else None
    free_gib = (max(0.0, total_b - used_b) / gib) if used_b is not None else None
    return {
        "vram_total_gib": total_gib,
        "vram_used_gib": used_gib,
        "vram_free_gib": free_gib,
        "gpu_card": card,
        "vram_source": "rocm-smi",
    }


def detect_hardware(target_dir=DEFAULT_DIR, repo_root=ROOT):
    """Inspect host RAM, GPU VRAM, free disk space, and build/scoria-serve."""
    vram = _detect_vram_sysfs() or _detect_vram_rocm_smi() or {
        "vram_total_gib": None,
        "vram_used_gib": None,
        "vram_free_gib": None,
        "gpu_card": None,
        "vram_source": None,
    }
    engine_bin = os.path.join(repo_root, "build", "scoria-serve")
    return {
        "ram_gib": _read_ram_gib(),
        "disk_free_gib": _disk_free_gib(target_dir),
        **vram,
        "engine_bin": engine_bin,
        "engine_built": os.path.isfile(engine_bin),
    }


def recommend(hw, manifest=None):
    """Recommend a .scoria pack and serve.py --profile for the detected hardware, from the pack manifest
    (tools/packs.json, or the live copy from Hugging Face the wizard passes in): the newest-generation pack whose
    hardware target matches."""
    m = manifest or packs.shipped()
    rec = packs.recommend(hw, m)
    if rec is None:   # no target matches (a manifest without one for this machine): the default pack
        d = next((p for p in m["packs"] if p.get("status") == "default"), None) or {"file": PACK_IQ5}
        prof = (d.get("targets") or [{"profile": "iq5"}])[0]["profile"]
        rec = {"pack": d["file"], "profile": prof, "reason": "No hardware target in the pack manifest matches this "
               "machine; this is the default pack.", "target": "", "generation": int(d.get("generation", 0))}
    seen = []
    if hw.get("ram_gib") is not None:
        seen.append(f"RAM {hw['ram_gib']:.1f} GiB")
    if hw.get("vram_free_gib") is not None:
        seen.append(f"free VRAM {hw['vram_free_gib']:.1f} GiB")
    if seen:
        rec["reason"] = rec["reason"] + " (this machine: " + ", ".join(seen) + ")"
    return rec


def build_download_cmd(hf_repo, target_dir, pack, cli="hf"):
    return [cli, "download", hf_repo, pack, *SUPPORT_FILES, "--local-dir", target_dir]


def build_serve_cmd(target_dir, pack, profile):
    pack_path = os.path.join(target_dir, pack)
    return [
        "python",
        "tools/serve.py",
        pack_path,
        "--profile",
        profile,
        "--model-dir",
        target_dir,
        "--port",
        "8090",
    ]


def build_parser():
    ap = argparse.ArgumentParser(
        description="Scan hardware, recommend a scoria pack/profile, and download model files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face repo ID")
    ap.add_argument("--dir", default=default_dir(), help="target local directory for downloaded files")
    ap.add_argument("--dry-run", action="store_true", help="print detected hardware and commands without downloading")
    ap.add_argument("-y", "--yes", action="store_true", help="download without interactive confirmation")
    return ap


def _fmt_gib(val):
    return f"{val:.1f} GiB" if val is not None else "unknown"


def main(argv=None):
    args = build_parser().parse_args(argv)
    hw = detect_hardware(target_dir=args.dir)
    m = packs.manifest()   # the live one from Hugging Face when reachable: new packs need no code update
    for p in m["packs"]:
        if p.get("size"):
            PACK_SIZE_BYTES[p["file"]] = p["size"]
    rec = recommend(hw, m)

    dl_cmd_display = build_download_cmd(args.hf_repo, args.dir, rec["pack"], cli="hf")
    serve_cmd = build_serve_cmd(args.dir, rec["pack"], rec["profile"])

    print("scoria setup wizard")
    print("===================")
    print("Detected hardware:")
    print(f"  Host RAM      : {_fmt_gib(hw.get('ram_gib'))}")
    if hw.get("vram_total_gib") is not None:
        gpu_tag = f" ({hw['gpu_card']})" if hw.get("gpu_card") else ""
        print(
            f"  GPU VRAM{gpu_tag}: {_fmt_gib(hw.get('vram_free_gib'))} free / "
            f"{_fmt_gib(hw.get('vram_total_gib'))} total "
            f"({_fmt_gib(hw.get('vram_used_gib'))} used)"
        )
    else:
        print("  GPU VRAM      : not detected")
    print(f"  Free disk     : {_fmt_gib(hw.get('disk_free_gib'))} (at {args.dir})")
    print(f"  scoria-serve  : {'found' if hw.get('engine_built') else 'not built'} ({hw.get('engine_bin')})")
    print()
    print("Recommendation:")
    print(f"  Pack          : {rec['pack']}")
    print(f"  Profile       : {rec['profile']}")
    print(f"  Download size : {_fmt_download_size(rec['pack'])} (needs {min_disk_gib(rec['pack']):.0f} GiB free)")
    print(f"  Why           : {rec['reason']}")
    print()

    warnings = []
    disk_free = hw.get("disk_free_gib")
    need_gib = min_disk_gib(rec["pack"])
    dl_size = _fmt_download_size(rec["pack"])
    if disk_free is not None and disk_free < need_gib:
        warnings.append(
            f"WARNING: Only {disk_free:.1f} GiB free at {args.dir}; "
            f"at least {need_gib:.0f} GiB is recommended ({dl_size} download)."
        )
    if not hw.get("engine_built"):
        warnings.append(
            "WARNING: build/scoria-serve is not built yet. Build it first with:\n"
            "  cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build -j"
        )
    for w in warnings:
        print(w)
    if warnings:
        print()

    print("Download command:")
    print(f"  {shlex.join(dl_cmd_display)}")
    print()
    print("Launch command:")
    print(f"  {shlex.join(serve_cmd)}")

    if args.dry_run:
        return 0

    if not args.yes:
        try:
            reply = input(f"\nDownload now ({dl_size})? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return 0
        if reply not in ("y", "yes"):
            print("Skipped download.")
            return 0

    cli = find_hf_cli()
    if not cli:
        print(
            "Error: neither 'hf' nor 'huggingface-cli' was found next to "
            f"{sys.executable} or in PATH.\n"
            "Install it with: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    dl_cmd = build_download_cmd(args.hf_repo, args.dir, rec["pack"], cli=cli)
    proc = subprocess.run(dl_cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
