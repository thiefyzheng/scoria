"""Run a fixed greedy token-ID workload on Scoria, Pyroclast and llama-server backends."""
import argparse
import json
import socket
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

from nano_cache import measure


def pyroclast(args, binary, prompt):
    # bench prepends BOS, then advances by --pp tokens per round.
    text = "The capital of France is"
    model = str(Path(args.model).resolve().parent)
    token_ids = subprocess.check_output([binary, "tokens", text, "--model", model], text=True)
    if list(map(int, token_ids.strip().split(","))) != prompt[1:]:
        raise RuntimeError("Pyroclast tokenization differs")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt"
        path.write_text(text)
        save = Path(tmp) / "generated"
        subprocess.run([binary, "bench", "--model", model, "--text", str(path),
                        "--ctx", "2048", "--pp", str(len(prompt)-1), "--tg", str(args.tokens),
                        "--rounds", "2", "--save", str(save), "--draft", "off", "--guess", "0",
                        "--temp", "0", "--seed", "42"], check=True)
        runs = [list(map(int, Path(f"{save}.{i}").read_text().split())) for i in range(2)]
        if any(len(ids) != args.tokens for ids in runs):
            raise RuntimeError("Pyroclast stopped early")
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
    parser.add_argument("--llama", action="append", default=[])
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    prompt = [1, 2599, 9056, 1398, 10188, 1460]
    if not (args.scoria or args.llama or args.pyroclast):
        parser.error("specify --scoria, --pyroclast or --llama")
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
    for binary in args.llama:
        outputs.extend(llama(args, binary, prompt))
    print("First output IDs:", outputs[0])
    for i, ids in enumerate(outputs[1:], 2):
        mismatch = next((p for p, (a, b) in enumerate(zip(outputs[0], ids)) if a != b), None)
        if mismatch is not None:
            print(f"Output {i} first differs at token {mismatch+1}")
    if all(ids == outputs[0] for ids in outputs):
        print("All greedy token IDs match.")
