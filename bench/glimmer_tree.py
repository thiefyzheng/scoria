"""Measure greedy Glimmer verification on a deterministic mixed prompt set."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

from glimmer_engines import scoria

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def prompts():
    rng = random.Random(310)
    topics = ("use binary search for a lower bound", "implement a moving average in one pass",
              "deduplicate objects by id preserving order", "implement a priority queue")
    groups = ("pair", "triple", "group of four", "group of five")
    roles = ("cook at a remote inn", "meteorologist on a ship", "night watchman at a museum",
             "travelling violinist")
    weather = ("heavy rain", "fog", "lightning", "blue sky")
    sounds = ("a whistle", "the bells", "thunder", "footsteps")
    lines = ("record %04d: pending", '<row id="%d">active</row>', "case %d: return true;",
             "sensor_%03d,OK,0.000")
    for i in range(4):
        split = "train" if i < 2 else "hold"
        name = f"{split}{i}"
        yield name + "code", (
            f"Write a Python function to {topics[i]}. Include a docstring and tests. "
            "Here is sample integer data.\n" + str([rng.randrange(500) for _ in range(220)]))
        yield name + "logic", (
            f"Find the best {groups[i]} of distinct entries, maximizing value for cost at most 50. "
            "Explain your reasoning.\n" + "".join(
                f"item {j} cost {rng.randrange(6, 31)} value {rng.randrange(10, 95)}\n"
                for j in range(63)))
        yield name + "prose", (
            f"Write an opening chapter about a {roles[i]}. Use these journal entries as background.\n"
            + "".join(f"Day {j}: We saw {rng.choice(weather)} and heard {rng.choice(sounds)}.\n"
                      for j in range(43)))
        yield name + "repeat", (
            "Continue the sequence exactly for 40 more lines without explanation.\n"
            + "".join(lines[i] % j + "\n" for j in range(92)))


def summarize(rows):
    rounds = sum(row["rounds"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    tokens = sum(len(row["tokens"]) for row in rows)
    elapsed = sum(row["decode_ms"] for row in rows)
    return dict(rounds=rounds, tokens_per_round=1 + accepted / rounds,
                decode_tps=1000 * tokens / elapsed)


def main():
    from gguf_tokenizer import GgufTokenizer


    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--server", default="build/scoria-serve")
    parser.add_argument("--baseline", type=Path, help="Compare generated IDs with a prior JSONL run")
    args = parser.parse_args()
    baseline = {}
    if args.baseline:
        with args.baseline.open() as source:
            for line in source:
                row = json.loads(line)
                baseline[row["name"]] = row["tokens"]
    rows = []
    mismatches = []
    tokenizer = GgufTokenizer(args.model)
    cmd = [args.server, args.model, "--ctx", "16384", "--kv", "8", "--dflash", args.draft]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        for name, task in prompts():
            ids = tokenizer.apply_chat_template([dict(role="user", content=task)], return_dict=False)
            result = scoria(proc, ids, 128)
            rows.append(dict(name=name, **result))
            print(json.dumps(rows[-1]), flush=True)
            if args.baseline and baseline.get(name) != result["tokens"]:
                mismatches.append(name)
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("Scoria worker failed")

    for group in ("train", "hold", ""):
        subset = [row for row in rows if row["name"].startswith(group)]
        print(group or "all", summarize(subset), file=sys.stderr)
    if mismatches:
        raise SystemExit(f"Generated IDs differ or baseline missing for {mismatches}")


if __name__ == "__main__":
    main()
