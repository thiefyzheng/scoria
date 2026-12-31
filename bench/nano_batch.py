"""Compare sequential and concurrent Nano requests on a private loopback API."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=18097)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)

    def chat(country, barrier=None):
        if barrier:
            barrier.wait(timeout=10)
        text = "Respond with only the requested capital city. " * 8 + "Country: " + country
        data = call("/v1/chat/completions", dict(messages=[dict(role="user", content=text)],
                    temperature=0, max_tokens=48, reasoning_effort="low"))
        return data["choices"], data["usage"]["prompt_tokens_details"]["cached_tokens"], data["timings"]["prompt_ms"]

    countries = ["France", "Italy", "Spain", "Japan"]
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(ROOT / "tools/serve.py"), str(args.model.resolve()),
               "--port", str(args.port), "--ctx", "2048", "--log", str(Path(tmp) / "requests.jsonl")]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            try:
                # Wait for our own startup banner before contacting the listener.
                for line in proc.stdout:
                    print(line.rstrip(), flush=True)
                    if "scoria serve on" in line:
                        break
                else:
                    raise RuntimeError("API did not start")
                chat("Canada")
                serial = [chat(c) for c in countries]
                barrier = threading.Barrier(len(countries))
                with concurrent.futures.ThreadPoolExecutor(len(countries)) as pool:
                    batch = list(pool.map(lambda c: chat(c, barrier), countries))
                for label, rows in [("serial", serial), ("concurrent", batch)]:
                    print(label, "cached", [r[1] for r in rows], "total prefill ms", sum(r[2] for r in rows))
                if [r[0] for r in serial] != [r[0] for r in batch]:
                    raise RuntimeError("different generated answers")
                if sum(r[1] > 0 for r in batch) != len(batch) - 1:
                    raise RuntimeError("expected one shared prefill")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
