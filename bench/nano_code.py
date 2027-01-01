"""Measure full code prefill and decode without the cache trace's serial fallback."""
import argparse
import os
import statistics
import time
import subprocess
import sys
from pathlib import Path

from nano_compare import caldera, llama, pyroclast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gguf_tokenizer import GgufTokenizer


def scoria(args, prompt, samples):
    env = dict(os.environ, SCORIA_NANO_STATS="1", SCORIA_NANO_CACHE_STATS="0",
               SCORIA_NANO_REUSE="0", SCORIA_NANO_5060M=str(args.layers))
    cmd = [args.scoria, args.model, "--ctx", str(args.ctx)]
    if args.dflash:
        cmd.extend(["--dflash", args.dflash])
    started = time.monotonic()
    with subprocess.Popen(cmd, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            if not proc.stdout.readline().startswith("READY"):
                raise RuntimeError("Scoria failed to load")
            ready = time.monotonic() - started
            print(f"Scoria ready in {ready:.2f} s", flush=True)
            runs = []
            for rep in range(2):
                print("G", args.tokens, 0, 1, 0, 42, 0, len(prompt), *prompt, file=proc.stdin, flush=True)
                ids = []
                ms = None
                for line in proc.stdout:
                    fields = line.split()
                    if fields[0] == "R":
                        if int(fields[1]) or int(fields[2]) != len(prompt):
                            raise RuntimeError(f"expected full prompt prefill: {line}")
                        ms = float(fields[3])
                    elif fields[0] == "T":
                        ids.extend(map(int, fields[1:]))
                    elif (fields[0] == "D" and len(ids) == args.tokens and ms
                          and int(fields[2]) == args.tokens and float(fields[3]) > 0):
                        print(f"Scoria pass {rep+1}: prefill {ms:.1f} ms ({len(prompt)*1000/ms:.2f} tok/s), "
                              f"decode {(args.tokens-1)*1000/float(fields[3]):.2f} tok/s, "
                              f"accepted {fields[6]}/{fields[5]}", flush=True)
                        samples[rep].append((ready, len(prompt)*1000/ms,
                                             (args.tokens-1)*1000/float(fields[3]),
                                             time.monotonic() - started))
                        runs.append(ids)
                        break
                    else:
                        raise RuntimeError(line)
                else:
                    raise RuntimeError("Scoria stopped early")
            return runs
        finally:
            if proc.poll() is None:
                print("Q", file=proc.stdin, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--short", action="store_true", help="use the six-token France prompt instead of code")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--trials", type=int, default=1, help="fresh Scoria processes, two passes each")
    p.add_argument("--layers", type=int, choices=[0, 4], default=0)
    p.add_argument("--source", type=Path, default=ROOT / "tools/serve.py")
    p.add_argument("--scoria", default=ROOT / "build/scoria-serve")
    p.add_argument("--dflash", type=Path, help="Nano DFlash2 adapter directory")
    p.add_argument("--pyroclast")
    p.add_argument("--caldera", help="path to basalt")
    p.add_argument("--caldera-model", help="corresponding .basalt or .caldera pack")
    p.add_argument("--llama")
    p.add_argument("--port", type=int, default=18096)
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()
    if args.short:
        args.length = 6
    if min(args.tokens, args.length) < 2 or args.length + args.tokens > args.ctx:
        p.error("invalid token counts or context limit")
    text = ("The capital of France is" if args.short else
            "Review this Python file for bugs and suggest fixes.\n" + args.source.read_text())
    if bool(args.caldera) != bool(args.caldera_model):
        p.error("provide --caldera and --caldera-model together")
    tokenizer = GgufTokenizer(args.model)
    prompt = [1] + tokenizer.encode(text, add_special_tokens=False)[:args.length-1]
    if len(prompt) != args.length:
        p.error("provide a longer source file")
    if args.trials < 1:
        p.error("--trials must be positive")
    samples = [[], []]
    runs = []
    for _ in range(args.trials):
        runs.extend(scoria(args, prompt, samples))
    if args.trials > 1:
        for rep, observations in enumerate(samples, 1):
            ready, pf, dec, elapsed = map(statistics.median, zip(*observations))
            print(f"Median pass {rep}: ready {ready:.2f} s, prefill {pf:.2f} tok/s, "
                  f"decode {dec:.2f} tok/s, cumulative wall {elapsed:.2f} s")
    if args.pyroclast:
        runs.extend(pyroclast(args, args.pyroclast, prompt, tokenizer.decode(prompt[1:])))
    if args.caldera:
        runs.extend(caldera(args, prompt))
    if args.llama:
        runs.extend(llama(args, args.llama, prompt))
    for i, ids in enumerate(runs[1:], 2):
        mismatch = next((j for j, (a, b) in enumerate(zip(runs[0], ids), 1) if a != b), None)
        print(f"Run {i} vs first Scoria run:", f"first difference at {mismatch}" if mismatch else "identical")
