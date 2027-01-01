"""Measure Nano decode on the same ordered set of prompts for each mode.

Every mode starts a new process. Prompt reuse is off and the expert cache
persists across requests. Report the first differing output position so
a changed continuation isn't mistaken for a pure throughput difference.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_tokenizer import GgufTokenizer


def generate(proc, prompt, count):
    print("G", count, 0, 1, 0, 42, 0, len(prompt), *prompt, file=proc.stdin, flush=True)
    ids = []
    for line in proc.stdout:
        fields = line.split()
        if fields[0] == "T":
            ids.extend(map(int, fields[1:]))
        elif fields[0] == "D" and len(ids) == count:
            steps, proposed, accepted = map(int, fields[4:7])
            if not (0 <= accepted <= proposed and steps == count - accepted):
                raise RuntimeError(f"invalid speculation counters {fields}")
            # Token one was produced by the prompt's final logits.
            return ids, (count-1)*1000 / float(fields[3]), proposed, accepted
        elif fields[0] != "R":
            raise RuntimeError(line)
    raise RuntimeError("engine exited early")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/scoria-serve")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--code-only", action="store_true", help="run the 128-token code case in isolation")
    parser.add_argument("--dflash", type=Path)
    args = parser.parse_args()
    short = [1, 2599, 9056, 1398, 10188, 1460]
    repeat = [1] + (short[1:] + [13125, 1452]) * 8
    code = "Review this Python file for bugs and suggest fixes.\n" + (ROOT / "tools/serve.py").read_text()
    tokens = GgufTokenizer(args.model).encode(code, add_special_tokens=False)
    cases = [("cold", short, 48), ("warm", short, 48), ("repeat", repeat, 96),
             ("code", [1] + tokens[:127], 128)]
    if args.code_only:
        cases = cases[-1:]
    modes = [("plain", []), ("lookup", ["--nano-lookup"])]
    if args.dflash:
        modes.append(("dflash", ["--dflash", args.dflash]))
    reference = {}
    env = dict(os.environ, SCORIA_NANO_REUSE="0", SCORIA_NANO_CACHE_STATS="0")
    for binary in filter(None, [args.baseline, args.binary]):
        print(binary, flush=True)
        for mode, flags in modes:
            cmd = [binary, args.model, "--ctx", "4096", *flags]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env) as proc:
                try:
                    if not proc.stdout.readline().startswith("READY "):
                        raise RuntimeError("startup failed")
                    for label, prompt, n in cases:
                        ids, rate, proposed, accepted = generate(proc, prompt, n)
                        ref = reference.setdefault(label, ids)
                        diff = next((i for i, (a, b) in enumerate(zip(ref, ids), 1) if a != b), None)
                        match = f"first difference at {diff}" if diff else "match"
                        print(f"{mode:7} {label:6} {rate:6.2f} tok/s  accepted {accepted}/{proposed}  "
                              f"vs first plain run: {match}", flush=True)
                finally:
                    if proc.poll() is None:
                        print("Q", file=proc.stdin, flush=True)


if __name__ == "__main__":
    main()
