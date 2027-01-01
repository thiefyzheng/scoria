"""Compare batched, paired and serial prefill using identical token IDs and greedy generation."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess


def run(args, paired, rows=0):
    env = dict(os.environ, SCORIA_NANO_REUSE="0", SCORIA_NANO_5060M=args.vault)
    env["SCORIA_NANO_PREFILL_ROWS"] = str(rows)
    env["SCORIA_NANO_CACHE_STATS"] = "0"
    if paired:
        env["SCORIA_NANO_PAIR_PREFILL"] = "1"
    else:
        env["SCORIA_NANO_PAIR_PREFILL"] = "0"
    with subprocess.Popen([args.binary, args.model, "--ctx", str(max(4096, args.length+64))],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            if not proc.stdout.readline().startswith("READY"):
                raise RuntimeError("engine failed to start")
            results, ms = [], []
            for n in (args.length, args.length, args.length+1, args.length):
                prompt = ([1, 2599, 9056, 1398, 10188, 1460, 13125, 1452]*(n//8+1))[:n]
                print("G",16,0,1,0,42,0,n,*prompt,file=proc.stdin,flush=True)
                ids = []
                for line in proc.stdout:
                    f = line.split()
                    if f[0] == "R":
                        ms.append(float(f[3]))
                    elif f[0] == "T":
                        ids.extend(map(int,f[1:]))
                    elif f[0] == "D" and len(ids) == 16:
                        results.append(ids)
                        break
                    else:
                        raise RuntimeError(line)
                else:
                    raise RuntimeError("worker died")
                print("batch" if rows else "pair" if paired else "serial", n, ms[-1], ids[:4],flush=True)
            print("warm median ms",statistics.median(ms[1:]),flush=True)
            return results
        finally:
            if proc.poll() is None:
                print("Q",file=proc.stdin,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--binary",default=Path(__file__).resolve().parents[1]/"build/scoria-serve")
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--vault",default="0")
    p.add_argument("--rows", type=int, default=64)
    args = p.parse_args()
    if not 4 <= args.rows <= 64 or args.rows % 4:
        p.error("--rows must be a multiple of 4 from 4 to 64")
    reference = run(args, False)
    if reference != run(args, True):
        raise SystemExit("paired output mismatch")
    if reference != run(args, True, args.rows):
        raise SystemExit("batched output mismatch")
    print("All IDs match")
