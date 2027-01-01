"""Run fixed greedy token IDs on Scoria, Pyroclast, Caldera and llama-server."""
import argparse
import json
import socket
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

from nano_cache import measure


def pyroclast(args, binary, prompt, text="The capital of France is"):
    # bench prepends BOS and advances by --pp per round. Give it exactly
    # one round of text so it repeats the same prefix instead of continuing.
    model = str(Path(args.model).resolve())
    token_ids = subprocess.check_output([binary, "tokens", text, "--model", model], text=True)
    if list(map(int, token_ids.strip().split(","))) != prompt[1:]:
        raise RuntimeError("Pyroclast tokenization differs")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt"
        path.write_text(text)
        save = Path(tmp) / "generated"
        subprocess.run([binary, "bench", "--model", model, "--text", str(path),
                        "--ctx", str(getattr(args, "ctx", 2048)), "--pp", str(len(prompt)-1), "--tg", str(args.tokens),
                        "--rounds", "2", "--save", str(save), "--draft", "off", "--guess", "0",
                        "--temp", "0", "--seed", "42"], check=True)
        runs = [list(map(int, Path(f"{save}.{i}").read_text().split())) for i in range(2)]
        if any(len(ids) != args.tokens for ids in runs):
            raise RuntimeError("Pyroclast stopped early")
        return runs


def caldera(args, prompt):
    # Caldera requires a separately packed model. Its native decode clock
    # includes the first generated token, unlike Pyroclast's bench clock.
    cmd = [args.caldera, "--serve", "--model", args.caldera_model,
           "--max-context", str(getattr(args, "ctx", 2048)), "--spec", "0", "--prompt-cache", "0"]
    runs = []
    start = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            def read():
                line = proc.stdout.readline()
                if not line.strip() or line.startswith("ERR"):
                    raise RuntimeError(line.strip() or "Caldera exited")
                return line.split()

            while read()[0] != "READY":
                pass
            print(f"Caldera ready in {time.monotonic()-start:.2f} s", flush=True)
            for i in range(2):
                ids = []
                print("GEN", args.tokens, "temperature=0", *prompt, file=proc.stdin, flush=True)
                while True:
                    row = read()
                    if row[0] == "T":
                        if not ids:
                            first = time.monotonic()
                        ids.append(int(row[1]))
                        last = time.monotonic()
                    elif row[0] == "DONE":
                        break
                if (len(row) < 9 or len(ids) != args.tokens or int(row[1]) != args.tokens
                        or int(row[2]) != len(prompt) or any(map(int, row[6:9]))
                        or float(row[3]) <= 0 or float(row[4]) <= 0):
                    raise RuntimeError(f"unexpected Caldera counts, speculation or reuse: {row}")
                print(f"Caldera pass {i+1}: prefill {row[3]} ms ({len(prompt)*1000/float(row[3]):.2f} tok/s), "
                      f"decode {args.tokens*1000/float(row[4]):.2f} native tok/s, "
                      f"{(args.tokens-1)/(last-first):.2f} tok/s after first token", flush=True)
                runs.append(ids)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=30):
                raise RuntimeError("Caldera failed on shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()
    return runs


def llama(args, binary, prompt):
    url = f"http://127.0.0.1:{args.port}"
    # Avoid sending a benchmark to an unrelated service already on the port.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    runs = []
    cmd = [binary, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
           "-np", "1", "-c", str(getattr(args, "ctx", 2048)), "--fit-target", "1536", *args.extra]
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
            cmd, stdout=log, stderr=log) as proc:
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("server not ready")
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            for i in range(2):
                payload = dict(prompt=prompt, n_predict=args.tokens, temperature=0, cache_prompt=False,
                               ignore_eos=True, return_tokens=True, seed=42)
                req = urllib.request.Request(url + "/completion", json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    result = json.load(r)
                t = result["timings"]
                if t["prompt_n"] != len(prompt) or len(result["tokens"]) != args.tokens:
                    raise RuntimeError(f"unexpected token counts {t}")
                print(f"{binary} pass {i+1}: prefill {t['prompt_ms']:.1f} ms, "
                      f"decode {(args.tokens-1)*1000/t['predicted_ms']:.2f} tok/s", flush=True)
                runs.append(result["tokens"])
        except Exception:
            log.seek(0)
            print(log.read()[-1800:])
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--scoria", action="append", default=[])
    parser.add_argument("--pyroclast")
    parser.add_argument("--caldera", help="path to basalt")
    parser.add_argument("--caldera-model", help="corresponding .basalt or .caldera pack")
    parser.add_argument("--llama", action="append", default=[])
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    prompt = [1, 2599, 9056, 1398, 10188, 1460]
    if bool(args.caldera) != bool(args.caldera_model):
        parser.error("provide --caldera and --caldera-model together")
    if not (args.scoria or args.llama or args.pyroclast or args.caldera):
        parser.error("specify --scoria, --pyroclast, --caldera or --llama")
    if not 2 <= args.tokens <= 2048-len(prompt):
        parser.error("token count out of range")
    outputs = []
    for binary in args.scoria:
        print(binary, flush=True)
        runs = measure(binary, args.model, 16384, prompt, args.tokens)
        outputs.extend(runs)
        if runs[0] != runs[1]:
            raise RuntimeError("Scoria repeated prompt changed output")
    if args.pyroclast:
        outputs.extend(pyroclast(args, args.pyroclast, prompt))
    if args.caldera:
        outputs.extend(caldera(args, prompt))
    for binary in args.llama:
        outputs.extend(llama(args, binary, prompt))
    print("First output IDs:", outputs[0])
    for i, ids in enumerate(outputs[1:], 2):
        mismatch = next((p for p, (a, b) in enumerate(zip(outputs[0], ids)) if a != b), None)
        if mismatch is not None:
            print(f"Output {i} first differs at token {mismatch+1}")
    if all(ids == outputs[0] for ids in outputs):
        print("All greedy token IDs match.")
