import argparse
import numpy as np

from pathlib import Path
from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import lift_tracks
from src.evaluation.metrics import evaluate_3d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=["vggt", "depth_anything"])
    parser.add_argument(
        "--data",
        default="../AML_project/Open-d4rt/data/worldtrack_release"
    )
    parser.add_argument(
        "--subset",
        default="configs/subsets/tapvid3d_test.txt"
    )
    args = parser.parse_args()

    for sample in load_tapvid3d(args.data, args.subset):
        name = sample["name"]
        path = Path("cache/depth") / args.model / f"{name}.npz"

        if not path.exists():
            print(f"Missing cache: {name}")
            continue

        with np.load(path) as data:
            depth = data["depth"]
            intrinsics = data["intrinsics"]

        gt = sample["gt_tracks"]
        visible = sample["gt_visible"]
        k = sample["intrinsics"]

        with np.errstate(divide="ignore", invalid="ignore"):
            tracks_2d = gt[..., :2] / gt[..., 2:3]
            tracks_2d = tracks_2d * k[:2] + k[2:]

        pred = lift_tracks(
            tracks_2d, visible, depth, intrinsics
        )

        pred_visible = visible & np.isfinite(pred).all(axis=-1)

        pred = np.where(np.isfinite(pred), pred, 0)

        metrics = evaluate_3d(sample, pred, pred_visible)

        print(name, metrics)


if __name__ == "__main__":
    main()