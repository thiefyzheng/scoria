"""Measure full code prefill and decode without the cache trace's serial fallback."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from nano_compare import llama

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gguf_tokenizer import GgufTokenizer


def scoria(args, prompt):
    env = dict(os.environ, SCORIA_NANO_STATS="1", SCORIA_NANO_CACHE_STATS="0",
               SCORIA_NANO_REUSE="0", SCORIA_NANO_5060M=str(args.layers))
    cmd = [args.scoria, args.model, "--ctx", str(args.ctx)]
    if args.dflash:
        cmd.extend(["--dflash", args.dflash])
    with subprocess.Popen(cmd, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            if not proc.stdout.readline().startswith("READY"):
                raise RuntimeError("Scoria failed to load")
            runs = []
            for rep in range(2):
                print("G", args.tokens, 0, 1, 0, 42, 0, len(prompt), *prompt, file=proc.stdin, flush=True)
                ids = []
                ms = None
                for line in proc.stdout:
                    fields = line.split()
                    if fields[0] == "R":
                        ms = float(fields[3])
                    elif fields[0] == "T":
                        ids.extend(map(int, fields[1:]))
                    elif fields[0] == "D" and len(ids) == args.tokens and ms:
                        print(f"Scoria pass {rep+1}: prefill {ms:.1f} ms ({len(prompt)*1000/ms:.2f} tok/s), "
                              f"decode {(args.tokens-1)*1000/float(fields[3]):.2f} tok/s, "
                              f"accepted {fields[6]}/{fields[5]}", flush=True)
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
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--layers", type=int, choices=[0, 4], default=0)
    p.add_argument("--source", type=Path, default=ROOT / "tools/serve.py")
    p.add_argument("--scoria", default=ROOT / "build/scoria-serve")
    p.add_argument("--dflash", type=Path, help="Nano DFlash2 adapter directory")
    p.add_argument("--llama")
    p.add_argument("--port", type=int, default=18096)
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()
    if min(args.tokens, args.length) < 2 or args.length + args.tokens > args.ctx:
        p.error("invalid token counts or context limit")
    text = "Review this Python file for bugs and suggest fixes.\n" + args.source.read_text()
    prompt = [1] + GgufTokenizer(args.model).encode(text, add_special_tokens=False)[:args.length-1]
    if len(prompt) != args.length:
        p.error("provide a longer source file")
    runs = scoria(args, prompt)
    if args.llama:
        runs.extend(llama(args, args.llama, prompt))
    for i, ids in enumerate(runs[1:], 2):
        mismatch = next((j for j, (a, b) in enumerate(zip(runs[0], ids), 1) if a != b), None)
        print(f"Run {i} vs first Scoria run:", f"first difference at {mismatch}" if mismatch else "identical")
