"""Assemble the Q6 table (2D tracking on TAP-Vid DAVIS) from evaluation CSVs.

Every row comes from ``scripts/evaluate.py`` with the same protocol: full
videos, first-visible queries, the 25 videos of ``davis_no_tuning.txt`` (the 5
tuning videos are excluded). Scores are means over videos. The script stops if
a file is missing or does not hold exactly these videos, so a partial run or
another protocol (e.g. the frame-0 scores of Step 1A) cannot enter the table.

    python -m scripts.make_2d_table
"""
import argparse
from pathlib import Path

import pandas as pd

METRICS = ["AJ", "APD", "OA"]
METHODS = [
    ("static", "Static (reference)"),
    ("lk", "Lucas-Kanade"),
    ("dino_sim", "DINOv3 similarity"),
    ("dino_proto", "DINOv3 prototype"),
    ("lk_dino", "LK + DINOv3"),
    ("dino_cv", "DINOv3 + constant velocity"),
    ("cotracker3", "CoTracker3"),
    ("vggt", "VGGT"),
    # Same Open-D4RT weights as the `d4rt` tracker, loaded with less RAM.
    ("d4rt_stock", "D4RT (Open-D4RT)"),
]


def make_table(results_dir, subset):
    names = set(subset.read_text().split())
    rows = []
    for tracker, method in METHODS:
        path = results_dir / f"{tracker}_{subset.stem}.csv"
        scores = pd.read_csv(path)
        scores = scores[scores["name"] != "mean"]
        if len(scores) != len(names) or set(scores["name"]) != names:
            raise ValueError(f"{path} does not hold exactly the {len(names)} videos of {subset}")
        if scores[METRICS].isna().any().any():
            raise ValueError(f"{path} has missing scores")
        rows.append({"tracker": tracker, "method": method, "videos": len(scores),
                     **scores[METRICS].mean().to_dict()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results/2d"))
    parser.add_argument("--subset", type=Path, default=Path("configs/subsets/davis_no_tuning.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/2d/table.csv"))
    args = parser.parse_args()

    table = make_table(args.results_dir, args.subset)
    table.to_csv(args.output, index=False)
    print("| Method | AJ | APD | OA |\n|---|---:|---:|---:|")
    for row in table.itertuples():
        print(f"| {row.method} | {row.AJ:.3f} | {row.APD:.3f} | {row.OA:.3f} |")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
