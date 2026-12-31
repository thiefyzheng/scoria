"""Check Nano prompt lookup proposals against normal target decoding."""
import argparse
from pathlib import Path
import subprocess


def run(args, lookup):
    cmd = [args.binary, args.model, "--ctx", "4096"]
    if lookup:
        cmd += ["--dflash", args.dflash] if args.dflash else ["--nano-lookup"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            if not proc.stdout.readline().startswith("READY"):
                raise RuntimeError("startup failed")
            runs = []
            for temp in (0, 0.6):
                phrase = [2599, 9056, 1398, 10188, 1460, 13125, 1452]
                for prompt in ([1]+[1263]*32, [1]+phrase*8, [1]+phrase*8,
                               [1]+phrase*3+[1263]+phrase[:5], [1]+[36296,2348,71294,1509,5944,1010]*8):
                    repeats = len(prompt)
                    print("G", args.tokens, temp, 0.95, 64, 42, 0, len(prompt), *prompt,
                          file=proc.stdin, flush=True)
                    ids = []
                    for line in proc.stdout:
                        f = line.split()
                        if f[0] == "T":
                            ids.extend(map(int, f[1:]))
                        elif f[0] == "D":
                            print(lookup, temp, repeats, f[3], "ms, drafted/accepted", f[5:], flush=True)
                            if len(ids) != args.tokens:
                                raise RuntimeError("early stop")
                            runs.append((ids, int(f[5]), int(f[6])))
                            break
                        elif f[0] != "R":
                            raise RuntimeError(line)
                    else:
                        raise RuntimeError("worker exited")
            return runs
        finally:
            if proc.poll() is None:
                print("Q", file=proc.stdin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--binary", default=Path(__file__).resolve().parents[1] / "build/scoria-serve")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--dflash")
    args = parser.parse_args()
    normal, lookup = run(args, False), run(args, True)
    for i, (a, b) in enumerate(zip(normal, lookup)):
        if a[0] != b[0]:
            raise RuntimeError(f"run {i} diverged at {next(j for j,(x,y) in enumerate(zip(a[0],b[0])) if x!=y)}")
    if not any(a for _, _, a in lookup) or not any(d > a for _, d, a in lookup):
        raise RuntimeError("did not exercise both acceptance and rejection")
    print("All generated IDs match")
