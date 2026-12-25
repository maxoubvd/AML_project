"""Per-group diagnostics behind the Q5 text: background points against dancer points.

Not an official metric: the Q6 table is the benchmark result. The script reads
the predictions cached by ``scripts/make_2d_qualitative.py`` and the automatic
fixed/moving candidates of Step 1A (made without any tracker prediction, not
reviewed by hand). Errors are in pixels of the 256x256 evaluation grid, over
the frames after each point's query frame.

    python -m scripts.analyze_q5 --data <davis.pkl>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.make_2d_qualitative import get_predictions, load_sample

TRACKERS = ["lk", "dino_sim", "dino_proto", "lk_dino", "dino_cv", "cotracker3", "vggt", "d4rt"]
THRESHOLDS = (1, 2, 4, 8, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--sequence", default="dance-twirl")
    parser.add_argument("--labels", default="results/gt-review/davis-frame0-motion-suggestions.csv")
    parser.add_argument("--cache", default="cache/predictions/2d")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sample = load_sample(args.data, args.sequence)
    labels = pd.read_csv(args.labels)
    labels = labels[labels["sequence"] == args.sequence].set_index("point_id")["point_candidate"]
    # Points first visible after frame 0 have no candidate label.
    groups = np.array([labels.get(i, "unlabelled") for i in sample["point_ids"]])

    frames, height, width, _ = sample["video"].shape
    scale = np.array([256 / width, 256 / height])
    gt, visible = sample["gt_tracks"] * scale, sample["gt_visible"]
    scored = np.arange(frames)[:, None] > sample["queries"][:, 0].astype(int)[None]

    rows = []
    for name in TRACKERS:
        tracks, predicted = get_predictions(name, sample, args.cache)
        error = np.linalg.norm(tracks * scale - gt, axis=-1)
        row = {"tracker": name}
        for group in ("fixed", "moving"):
            mask = scored & visible & (groups == group)[None]
            row[f"{group}_points"] = int((groups == group).sum())
            row[f"{group}_median_error_px"] = np.median(error[mask])
            row[f"{group}_apd"] = np.mean([(error[mask] < t).mean() for t in THRESHOLDS])
            row[f"{group}_missed"] = (~predicted[mask]).mean()  # visible in GT, predicted occluded
        row["occluded_called_visible"] = predicted[scored & ~visible].mean()
        rows.append(row)

    table = pd.DataFrame(rows)
    output = args.output or Path(f"results/2d/q5_{args.sequence}_groups.csv")
    table.to_csv(output, index=False)
    print(table.round(2).to_string(index=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
