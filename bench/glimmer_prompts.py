"""Generate Glimmer comparison IDs from a local GGUF and WikiText test file."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_tokenizer import GgufTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("wiki", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tok = GgufTokenizer(args.model)
    question = "Write a Python function that merges two sorted lists. Explain its complexity."
    suffix = tok.apply_chat_template([dict(role="user", content=question)], return_dict=False)
    with args.wiki.open(encoding="utf-8") as f:
        prefix = tok.encode(f.read(80000))
    args.out.mkdir(exist_ok=True, parents=True)
    for n in (512, 8192):
        if not len(suffix) <= n <= len(prefix) + len(suffix):
            parser.error(f"Cannot construct {n} tokens from this source and template")
        raw = ",".join(map(str, prefix[:n - len(suffix)] + suffix)).encode()
        path = args.out / f"glim{n}.ids"
        path.write_bytes(raw)
        print(hashlib.sha256(raw).hexdigest(), path)


if __name__ == "__main__":
    main()
