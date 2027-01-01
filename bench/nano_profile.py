"""Rank expert counts from SCORIA_NANO_PROFILE=1 stderr logs."""
import argparse
from collections import Counter
from pathlib import Path


def rank(paths, limit):
    counts = Counter()
    for path in paths:
        with path.open() as log:
            for line in log:
                if line.startswith("nano_route "):
                    _, key, count = line.split()
                    counts[int(key)] += int(count)
    if not counts or limit < 1:
        raise ValueError("need positive --limit and at least one nano_route record")
    return [key for key, _ in counts.most_common(limit)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    print("nano-v1", *rank(args.logs, args.limit), sep="\n")
