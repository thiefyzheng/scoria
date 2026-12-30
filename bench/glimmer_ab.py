#!/usr/bin/env python3
"""Standalone A/B benchmark CLI for scoria-run (baseline vs candidate Glimmer)."""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
from statistics import median

PAT = {
    "load": re.compile(r"loaded muse-glimmer.*? in ([\d.]+) s(?: \(upload ([\d.]+) s\))?.*?VRAM used ([\d.]+) GiB"),
    "prefill": re.compile(r"(?:prefilled|fed) (\d+) tokens.*? in ([\d.]+) s = ([\d.]+) tok/s"),
    "tokens": re.compile(r"^generated:\s*(.*)$", re.M),
    "decode": re.compile(
        r"^(\d+) tokens in ([\d.]+) s = ([\d.]+) tok/s"
        r"(?: \(steps=(\d+), AL=([\d.]+), draft=([\d.]+)ms verify=([\d.]+)ms inject=([\d.]+)ms\))?$",
        re.M,
    ),
    "agents": re.compile(
        r"(\d+) agents x (\d+) tokens in ([\d.]+) s = ([\d.]+) tok/s aggregate \(([\d.]+) tok/s per agent\)"
    ),
}

def build_cmd(binary, a):
    cmd = [binary, a.pack, "--ids-file", a.ids_file, "--ctx", str(a.ctx)]
    if a.gen is not None:
        cmd += ["--gen", str(a.gen)]
    if a.agents is not None:
        cmd += ["--agents", str(a.agents)]
    if a.dflash:
        cmd += ["--dflash", a.dflash]
    if a.prefill is not None:
        cmd += ["--prefill"] + ([str(a.prefill)] if a.prefill > 0 else [])
    return cmd

def parse_out(text):
    m = {}
    if r := PAT["load"].search(text):
        m["load_s"], m["vram_gib"] = float(r.group(1)), float(r.group(3))
        if r.group(2): m["upload_s"] = float(r.group(2))
    if r := PAT["prefill"].search(text):
        m["prompt_toks"], m["prefill_s"], m["prefill_tps"] = int(r.group(1)), float(r.group(2)), float(r.group(3))
    if r := PAT["tokens"].search(text):
        m["tokens"] = [int(x) for x in r.group(1).split()]
    if r := PAT["decode"].search(text):
        m["gen_toks"], m["decode_s"], m["decode_tps"] = int(r.group(1)), float(r.group(2)), float(r.group(3))
        if r.group(4):
            m.update(steps=int(r.group(4)), al=float(r.group(5)),
                     draft_ms=float(r.group(6)), verify_ms=float(r.group(7)), inject_ms=float(r.group(8)))
    if r := PAT["agents"].search(text):
        m.update(agents=int(r.group(1)), gen_toks=int(r.group(2)), decode_s=float(r.group(3)),
                 agg_tps=float(r.group(4)), per_agent_tps=float(r.group(5)))
    return m

def run_one(binary, a):
    cmd, t0 = build_cmd(binary, a), time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = round(time.perf_counter() - t0, 4)
    return {"cmd": cmd, "rc": p.returncode, "wall_s": wall_s,
            "metrics": parse_out(p.stdout), "stderr": p.stderr.strip()}

def parity(bt, ct):
    if bt is None or ct is None:
        return {"checked": False}
    mm = next((i for i, (x, y) in enumerate(zip(bt, ct)) if x != y), None)
    if mm is None and len(bt) != len(ct): mm = min(len(bt), len(ct))
    return {"checked": True, "exact": mm is None, "first_mismatch": mm,
            "baseline_len": len(bt), "candidate_len": len(ct)}

def ratio(b, c):
    return round(c / b, 4) if (b and c) else None

def main():
    ap = argparse.ArgumentParser(description="A/B benchmark scoria-run baseline vs candidate Glimmer")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--prefill", nargs="?", type=int, const=-1)
    ap.add_argument("--dflash")
    ap.add_argument("--agents", type=int)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--json", dest="json_out")
    a = ap.parse_args()

    if a.runs < 1 or a.gen < 1 or (a.agents is not None and a.agents < 1):
        ap.error("runs, gen and agents must be positive")
    if a.agents and a.dflash:
        ap.error("agent mode bypasses DFlash")

    res = {"baseline": [], "candidate": []}
    pairs = [("baseline", a.baseline), ("candidate", a.candidate)]
    checks = []
    for i in range(a.runs):
        for key, binary in (pairs if i % 2 == 0 else reversed(pairs)):
            run = run_one(binary, a)
            metrics = run["metrics"]
            if run["rc"] or metrics.get("gen_toks") != a.gen:
                sys.exit(f"{binary} failed or returned incomplete metrics: {run}")
            if not a.agents and len(metrics.get("tokens", [])) != a.gen:
                sys.exit(f"{binary} returned incomplete token IDs")
            res[key].append(run)
        checks.append(parity(*(res[k][-1]["metrics"].get("tokens") for k in res)))

    medians = {}
    for key, runs in res.items():
        medians[key] = {name: median(r["metrics"][name] for r in runs)
                        for name in runs[0]["metrics"] if name != "tokens"}
    speeds = {name: ratio(value, medians["candidate"].get(name))
              for name, value in medians["baseline"].items() if name.endswith("_tps")}
    report = {"args": vars(a), "runs": res, "parity": checks,
              "medians": medians, "speedup_cand_over_base": speeds}
    out = json.dumps(report, indent=2)
    if a.json_out:
        Path(a.json_out).write_text(out + "\n")
    else:
        print(out)
    sys.exit(0 if all(check.get("exact", True) for check in checks) else 1)

if __name__ == "__main__":
    main()
