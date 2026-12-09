#!/usr/bin/env python3
"""Compare scoria-run --dump logits with ref/ref_forward.py's npz: per-position KLD(ref || engine), top-1, top-5.
usage: compare_logits.py ENGINE_DUMP.bin REF.npz"""
import sys
import numpy as np


def main():
    ref = np.load(sys.argv[2])
    rl = ref["logits"].astype(np.float64)
    n, v = rl.shape
    el = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, v)[:n].astype(np.float64)

    def lsm(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    lr, le = lsm(rl), lsm(el)
    kld = (np.exp(lr) * (lr - le)).sum(-1)
    for i in range(n):
        tr, te = np.argsort(-rl[i])[:5], np.argsort(-el[i])[:5]
        print(f"pos {i}: KLD {kld[i]:.5f}  top1 ref {tr[0]} eng {te[0]} {'OK' if tr[0] == te[0] else 'DIFF'}  "
              f"top5 overlap {len(set(tr) & set(te))}/5  max|dlogit| {np.abs(rl[i] - el[i]).max():.3f}")
    print(f"mean KLD {kld.mean():.5f}; top-1 agreement {np.mean(rl.argmax(-1) == el.argmax(-1)) * 100:.1f}%")


if __name__ == "__main__":
    main()
