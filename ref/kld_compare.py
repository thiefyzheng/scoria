"""Paired comparison of KLD runs scored on the same tokens (same --text/--chunks/--ctx).

usage: kld_compare.py run1.kl.npz [run2.kl.npz ...] [--base N]

Prints each spec's mean KLD with a chunk-level standard error, then every spec's difference from
the base spec (default: the first one) with a paired standard error over chunks. Differences
are paired, so noise shared by all specs on the same text cancels out; the error bars are much
tighter than the per-spec ones.
"""
import sys
import numpy as np


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    base = int(sys.argv[sys.argv.index("--base") + 1]) if "--base" in sys.argv else 0
    if "--base" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--base") + 1])
    names, kl = [], []
    for path in args:
        z = np.load(path)
        for j, spec in enumerate(z["specs"]):
            names.append(str(spec))
            kl.append(z[f"s{j}"].astype(np.float64))
    shapes = {k.shape for k in kl}
    if len(shapes) != 1:
        sys.exit(f"runs scored different token sets: {shapes}")
    B = kl[0].shape[0]
    cm = np.stack([k.mean(1) for k in kl])   # [spec, chunk]
    w = max(len(n) for n in names)
    print(f"{B} chunks x {kl[0].shape[1]} scored tokens")
    for i, n in enumerate(names):
        se = cm[i].std(ddof=1) / np.sqrt(B)
        d = cm[i] - cm[base]
        dse = d.std(ddof=1) / np.sqrt(B)
        rel = "" if i == base else f"   vs base {d.mean():+.5f} ±{dse:.5f} ({d.mean() / cm[base].mean():+.1%}, z {d.mean() / dse:+.1f})"
        print(f"{i:2d} {n:{w}s}  KLD {cm[i].mean():.5f} ±{se:.5f}{rel}")


if __name__ == "__main__":
    main()
