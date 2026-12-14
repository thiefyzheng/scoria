#!/usr/bin/env python3
"""Time decode speed against a running llama-server (handles speculative decoding).

usage: specbench.py [--url http://127.0.0.1:8080] [--n 512] [--reps 2] [--prompts FILE]
--prompts: one prompt per line instead of the three built in; prints totals (tokens / decode time) at the end.
Prints per-prompt decode tok/s (from server timings) and draft acceptance.
"""
import argparse, json, statistics, urllib.request

PROMPTS = {
    "code": "Write a complete Python implementation of a thread-safe LRU cache with TTL expiry, "
            "type hints, docstrings and pytest unit tests.",
    "prose": "Write a long, detailed essay about the history of the printing press and its effects "
             "on European society, science and religion.",
    "json": "Generate a JSON array of 40 fictional employees. Each has id, name, email, department, "
            "title, salary, start_date and a skills list. Output only JSON.",
}


def run(url, prompt, n):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n, "temperature": 0.0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    t = d.get("timings", {})
    acc = None
    if t.get("draft_n"):
        acc = t.get("draft_n_accepted", 0) / t["draft_n"]
    return t.get("predicted_per_second"), t.get("predicted_n"), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prompts", default=None, help="file with one prompt per line")
    a = ap.parse_args()
    prompts = PROMPTS
    if a.prompts:
        with open(a.prompts) as f:
            prompts = {f"p{i:02d}": l.strip() for i, l in enumerate(f) if l.strip()}
        if not prompts:
            ap.error(f"--prompts {a.prompts}: no prompts in the file")
    run(a.url, "Say hi.", 16)  # warmup
    allv = []
    tot_n = tot_s = 0.0
    for name, p in prompts.items():
        res = [run(a.url, p, a.n) for _ in range(a.reps)]
        for r in res:
            if r[0]:
                tot_n += r[1]; tot_s += r[1] / r[0]
        tps = statistics.median(r[0] for r in res)
        allv.append(tps)
        acc = res[-1][2]
        print(f"{name:6s} {tps:8.1f} tok/s  n={res[-1][1]}  accept={'-' if acc is None else f'{acc:.2f}'}")
    print(f"mean   {statistics.mean(allv):8.1f} tok/s")
    if tot_s:
        print(f"total  {tot_n / tot_s:8.1f} tok/s  ({int(tot_n)} tokens)")


if __name__ == "__main__":
    main()
