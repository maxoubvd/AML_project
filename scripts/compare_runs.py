"""Paired comparison of two result files written by ``scripts/evaluate.py``.

For each metric: the two means, the mean per-sequence difference, a 95%
bootstrap interval of that difference (sequences resampled with replacement),
and the number of sequences where the second run is better / worse. The
interval covers the choice of sequences only, not the training seed.

    python -m scripts.compare_runs results/2d/d4rt_stock_davis_no_tuning.csv \
        results/2d/d4rt_lora_r8_davis_no_tuning.csv
"""
import argparse
import csv

import numpy as np


def read(path):
    with open(path, newline="") as f:
        rows = {r.pop("name"): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    rows.pop("mean", None)
    return rows


def compare(base, other, metric, samples=10_000, seed=0):
    if set(base) != set(other):
        raise ValueError("The two files do not hold the same sequences.")
    names = sorted(base)
    a = np.array([base[n][metric] for n in names])
    b = np.array([other[n][metric] for n in names])
    diff = b - a
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(samples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return {"base": a.mean(), "other": b.mean(), "diff": diff.mean(), "low": low, "high": high,
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("other", nargs="+")
    args = parser.parse_args()
    base = read(args.base)
    for path in args.other:
        print(path)
        other = read(path)
        for metric in next(iter(base.values())):
            r = compare(base, other, metric)
            print(f"  {metric:7s} {r['base']:.3f} -> {r['other']:.3f}  diff {r['diff']:+.3f} "
                  f"[{r['low']:+.3f}, {r['high']:+.3f}]  better {r['better']}, worse {r['worse']}")


if __name__ == "__main__":
    main()
