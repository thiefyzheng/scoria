"""Build a Nano expert ranking from held-out source files in one server run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from nano_profile import rank

ROOT = Path(__file__).resolve().parents[1]


def collect(server, model, prompts, tokens, log):
    env = dict(os.environ, SCORIA_NANO_PROFILE="1", SCORIA_NANO_REUSE="0",
               SCORIA_NANO_CACHE_STATS="0")
    env.pop("SCORIA_NANO_PRELOAD", None)
    with log.open("w") as err, subprocess.Popen(
            [server, model, "--ctx", "4096"], env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err, text=True) as proc:
        try:
            if not proc.stdout.readline().startswith("READY"):
                raise RuntimeError("calibration server failed to load")
            for ids in prompts:
                print("G", tokens, 0, 1, 0, 42, 0, len(ids), *ids, file=proc.stdin, flush=True)
                for line in proc.stdout:
                    if line.startswith("D "):
                        break
                    if not line.startswith(("R ", "T ")):
                        raise RuntimeError(f"unexpected server response: {line}")
                else:
                    raise RuntimeError("server exited during calibration")
            print("Q", file=proc.stdin, flush=True)
            if proc.wait(timeout=60):
                raise RuntimeError("calibration server failed on shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--scoria", default=ROOT / "build/scoria-serve")
    parser.add_argument("--length", type=int, default=1536, help="maximum prompt tokens per file")
    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--limit", type=int, default=9000)
    args = parser.parse_args()
    if args.length < 2 or args.tokens < 1 or args.length + args.tokens > 4096 or args.limit < 1:
        parser.error("invalid token counts or limit")
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_tokenizer import GgufTokenizer
    tokenizer = GgufTokenizer(args.model)
    prompts = []
    for path in args.sources:
        text = "Explain the code and identify any edge cases.\n" + path.read_text()
        prompts.append([1] + tokenizer.encode(text, add_special_tokens=False)[:args.length-1])
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "routes"
        try:
            collect(args.scoria, args.model, prompts, args.tokens, log)
            print("nano-v1", *rank([log], args.limit), sep="\n")
        except Exception:
            if log.exists():
                print(log.read_text()[-2000:], file=sys.stderr)
            raise
