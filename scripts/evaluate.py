
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from src.tracking.cotracker import CoTracker3
from src.tracking.d4rt import D4RT
from src.datasets.tapvid import load_tapvid
from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.base import StaticTracker2D, StaticTracker3D
from src.evaluation.metrics import evaluate_2d, evaluate_3d


def load_saved_predictions(sample, folder):

    path = Path(folder) / f"{sample['name']}_predictions.npz"

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:

        for key in ["queries", "gt_tracks", "gt_visible", "intrinsics"]:

            if (
                data[key].shape != sample[key].shape
                or not np.allclose(
                    data[key], sample[key], equal_nan=True
                )
            ):
                raise ValueError(
                    f"{sample['name']}: mismatch in {key}"
                )

        tracks = data["tracks"]
        visible = data["visible"].astype(bool)

    if tracks.shape != sample["gt_tracks"].shape:
        raise ValueError("Invalid prediction shape")

    if visible.shape != sample["gt_visible"].shape:
        raise ValueError("Invalid visibility shape")

    return tracks, visible


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task", choices=["2d", "3d"], required=True
    )

    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", default=None)

    parser.add_argument(
        "--tracker",
        choices=["static", "gt", "cotracker3", "d4rt"],
        default="static"
    )

    parser.add_argument(
        "--official-queries",
        action="store_true"
    )

    parser.add_argument(
        "--predictions-dir",
        default=None,
        help="Evaluate saved D4RT predictions without inference"
    )

    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    if args.task == "3d" and args.tracker == "cotracker3":
        parser.error("CoTracker3 only supports 2D tracking")

    if args.task == "2d" and args.tracker == "d4rt":
        parser.error("D4RT only supports 3D tracking")

    if args.task == "2d" and args.official_queries:
        parser.error("Official queries option is only for 3D")

    if args.predictions_dir and (
        args.task != "3d"
        or args.tracker != "d4rt"
        or not args.official_queries
    ):
        parser.error(
            "Saved predictions require 3D D4RT and official queries"
        )

    tracker = None

    if args.task == "2d":

        samples = load_tapvid(args.data, args.subset)
        evaluate = evaluate_2d

        if args.tracker == "cotracker3":
            tracker = CoTracker3()
        elif args.tracker == "static":
            tracker = StaticTracker2D()

    else:

        samples = load_tapvid3d(
            args.data,
            args.subset,
            official_queries=args.official_queries
        )

        evaluate = evaluate_3d

        if not args.predictions_dir:

            if args.tracker == "d4rt":
                tracker = D4RT()
            elif args.tracker == "static":
                tracker = StaticTracker3D()

    results = []
    seen = set()

    for sample in samples:

        name = sample["name"]

        if name in seen:
            raise ValueError(f"Duplicate sequence: {name}")

        seen.add(name)

        if args.predictions_dir:

            tracks, visible = load_saved_predictions(
                sample, args.predictions_dir
            )

        elif args.tracker == "gt":

            tracks = sample["gt_tracks"]
            visible = sample["gt_visible"]

        elif args.task == "2d":

            tracks, visible = tracker.track(
                sample["video"],
                sample["queries"]
            )

        else:

            tracks, visible = tracker.track(
                sample["video"],
                sample["queries"],
                sample["intrinsics"]
            )

        scores = evaluate(sample, tracks, visible)

        results.append({
            "name": name,
            **scores
        })

        print(name, scores)

    if not results:
        raise ValueError("No sequences found")

    if args.subset:

        expected = set(
            Path(args.subset).read_text().split()
        )

        if seen != expected:
            raise ValueError(
                f"Missing sequences: {expected - seen}"
            )

    df = pd.DataFrame(results)
    mean = df.mean(numeric_only=True)

    df.loc[len(df)] = {
        "name": "mean",
        **mean.to_dict()
    }

    suffix = "_official" if args.official_queries else ""

    if args.predictions_dir:
        suffix += "_saved"

    output = (
        Path(args.output)
        if args.output
        else Path("results") / args.task /
        f"{args.tracker}{suffix}.csv"
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    print(mean)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
