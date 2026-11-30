import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from src.tracking.cotracker import CoTracker3
from src.datasets.tapvid import load_tapvid
from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.base import StaticTracker2D, StaticTracker3D
from src.tracking.lifting import lift_tracks
from src.evaluation.metrics import evaluate_2d, evaluate_3d


DEPTH_TRACKERS = {
    "vggt_gt2d": "vggt",
    "depth_anything_gt2d": "depth_anything"
}


def evaluate_depth_tracks(sample, model, cache_dir):
    path = Path(cache_dir) / model / f"{sample['name']}.npz"

    if not path.exists():
        raise FileNotFoundError(f"Missing depth cache: {path}")

    with np.load(path) as data:
        depth = data["depth"]

    gt = sample["gt_tracks"]
    visible = sample["gt_visible"]
    k = sample["intrinsics"]

    with np.errstate(divide="ignore", invalid="ignore"):
        uv = gt[..., :2] / gt[..., 2:3]
        uv = uv * k[:2] + k[2:]

    intrinsics = np.tile(k, (len(gt), 1))

    tracks = lift_tracks(
        uv, visible, depth, intrinsics
    )

    valid = np.isfinite(tracks).all(axis=-1)
    pred_visible = visible & valid & (tracks[..., 2] > 0)

    tracks = np.where(np.isfinite(tracks), tracks, 0)

    return tracks, pred_visible


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task", choices=["2d", "3d"], required=True
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--cache-dir", default="cache/depth")

    parser.add_argument(
        "--tracker",
        choices=[
            "static", "gt", "cotracker3",
            "vggt_gt2d", "depth_anything_gt2d"
        ],
        default="static"
    )

    args = parser.parse_args()

    if args.task == "3d" and args.tracker == "cotracker3":
        parser.error("CoTracker3 only supports 2D tracking")

    if args.task == "2d" and args.tracker in DEPTH_TRACKERS:
        parser.error("Depth lifting requires task 3d")

    if args.task == "2d":
        samples = load_tapvid(args.data, args.subset)
        tracker = (
            CoTracker3() if args.tracker == "cotracker3"
            else StaticTracker2D()
        )
        evaluate = evaluate_2d

    else:
        samples = load_tapvid3d(args.data, args.subset)
        tracker = StaticTracker3D()
        evaluate = evaluate_3d

    results = []

    for sample in samples:

        if args.tracker == "gt":
            tracks = sample["gt_tracks"]
            visible = sample["gt_visible"]

        elif args.tracker in DEPTH_TRACKERS:
            tracks, visible = evaluate_depth_tracks(
                sample,
                DEPTH_TRACKERS[args.tracker],
                args.cache_dir
            )

        elif args.task == "2d":
            tracks, visible = tracker.track(
                sample["video"], sample["queries"]
            )

        else:
            tracks, visible = tracker.track(
                sample["video"], sample["queries"],
                sample["intrinsics"]
            )

        scores = evaluate(sample, tracks, visible)
        results.append({"name": sample["name"], **scores})
        print(sample["name"], scores)

    if not results:
        raise ValueError("No sequences found")

    df = pd.DataFrame(results)
    mean = df.mean(numeric_only=True)
    df.loc[len(df)] = {"name": "mean", **mean.to_dict()}

    output = Path("results") / args.task
    output.mkdir(parents=True, exist_ok=True)

    df.to_csv(output / f"{args.tracker}.csv", index=False)
    print(mean)


if __name__ == "__main__":
    main()