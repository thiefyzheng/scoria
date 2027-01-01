"""Compare greedy execution with and without the Nano expert cache."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def measure(binary, model, mib, prompt, tokens):
    env = dict(os.environ, SCORIA_NANO_CACHE_MIB=str(mib), SCORIA_NANO_CACHE_STATS="1",
               SCORIA_NANO_REUSE="0")
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
        [binary, model, "--ctx", "2048"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=log, text=True,
    ) as engine:
        def read():
            line = engine.stdout.readline()
            if not line:
                log.seek(0)
                raise RuntimeError(log.read()[-1500:])
            return line.split()

        if read()[0] != "READY":
            raise RuntimeError("engine failed to start")
        results = []
        for _ in range(2):
            print("G", tokens, 0, 1, 0, 42, 0, len(prompt), *prompt, file=engine.stdin, flush=True)
            generated = []
            while True:
                fields = read()
                if fields[0] == "R":
                    prefill_ms = float(fields[3])
                elif fields[0] == "T":
                    generated.extend(map(int, fields[1:]))
                elif fields[0] == "D" and len(generated) == tokens:
                    results.append((generated, prefill_ms, float(fields[3])))
                    break
                else:
                    raise RuntimeError(" ".join(fields))
        engine.stdin.close()
        if engine.wait():
            raise RuntimeError("engine failed")
        log.seek(0)
        lines = log.read()
    stats = [(int(h), int(m), int(b)) for h, m, b in re.findall(
        r"nano_cache hits=(\d+) misses=(\d+) bytes=(\d+)", lines)]
    steps = len(prompt) + tokens - 1
    if len(stats) != 2 * steps:
        raise RuntimeError("missing cache telemetry")
    print(lines.splitlines()[0])
    for i, (_, prefill, decode) in enumerate(results):
        # The first generated token comes from prefill.
        h, m, b = map(sum, zip(*stats[i*steps + len(prompt):(i+1)*steps]))
        print(f"{mib} MiB pass {i+1}: prefill {prefill:.0f} ms, decode {(tokens-1)*1000/decode:.2f} tok/s,"
              f" {h/(h+m):.1%} hits, {b/(tokens-1)/2**20:.1f} MiB/step", flush=True)
    return [r[0] for r in results]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--binary", default=Path(__file__).resolve().parents[1] / "build/scoria-serve")
    parser.add_argument("--mib", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=48)
    args = parser.parse_args()
    prompt = [1, 2599, 9056, 1398, 10188, 1460]  # The capital of France is
    if not 2 <= args.tokens <= 2048 - len(prompt) or args.mib <= 0:
        parser.error("invalid token count or cache budget")
    reference = measure(args.binary, args.model, 0, prompt, args.tokens)
    cached = measure(args.binary, args.model, args.mib, prompt, args.tokens)
    if any(ids != reference[0] for ids in reference + cached):
        raise SystemExit("greedy token mismatch")
    print("All generated token IDs match.")
