"""Check Nano conversation reuse against a full replay with the same warm expert cache budget."""
import argparse
import os
from pathlib import Path
import subprocess


def run(args, reuse):
    env = dict(os.environ, SCORIA_NANO_REUSE=str(int(reuse)))
    with subprocess.Popen([args.binary, args.model, "--ctx", "2048"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        def request(prompt, count, expected, temp=0, top_k=40):
            print("G", count, temp, 0.95, top_k, 42, 0, len(prompt), *prompt, file=engine.stdin, flush=True)
            result = []
            for line in engine.stdout:
                parts = line.split()
                if parts[0] == "R":
                    used = expected if reuse else 0
                    if list(map(int, parts[1:3])) != [used, len(prompt) - used]:
                        raise RuntimeError(line)
                    print(f"reuse={reuse} prompt={len(prompt)} reused={used} prefill={parts[3]} ms", flush=True)
                elif parts[0] == "T":
                    result.extend(map(int, parts[1:]))
                elif parts[0] == "D" and len(result) == count:
                    print(f"decode={(count-1)*1000/float(parts[3]):.2f} tok/s", flush=True)
                    return result
                else:
                    raise RuntimeError(line)
            raise RuntimeError("engine exited early")

        try:
            if not engine.stdout.readline().startswith("READY "):
                raise RuntimeError("startup failed")
            prompt = [1, 2599, 9056, 1398, 10188, 1460]
            first = request(prompt, 48, 0)
            extended = prompt + first + [2599, 9056]
            second = request(extended, 16, len(prompt) + len(first) - 1)
            # A client may strip reasoning or edit only the assistant answer.
            branch = request(extended + [1398, 1460], 8, len(extended))
            edited = extended + second
            edited[2] = 1398
            third = request(edited, 8, 0, 0.6)
            short = request(prompt, 8, 0)
            # Isolate exact retries from partial-prefix reuse.
            request([1, 9056], 2, 0)
            base = prompt * 21
            retries = [request(base, 8, 0, 0.6), request(base, 8, len(base)),
                       request(base, 8, len(base), 0.6, 0), request(base, 8, len(base), 0.6)]
            assert retries[0] == retries[-1]
            return first, second, branch, third, short, retries
        finally:
            engine.stdin.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--binary", default=Path(__file__).resolve().parents[1] / "build/scoria-serve")
    args = parser.parse_args()
    reference, cached = run(args, False), run(args, True)
    if reference != cached:
        for name, a, b in zip(("first", "second", "branch", "edited", "short", "retries"), reference, cached):
            if a != b:
                print(name, a, b)
        raise SystemExit("Token mismatch")
    print("All token IDs match.")
