import argparse
import numpy as np

from pathlib import Path
from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import lift_tracks


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["vggt", "depth_anything"]
    )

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

        gt = sample["gt_tracks"]
        visible = sample["gt_visible"]
        k = sample["intrinsics"]

        _, h, w, _ = sample["video"].shape

        with np.errstate(divide="ignore", invalid="ignore"):
            uv = gt[..., :2] / gt[..., 2:3]
            uv = uv * k[:2] + k[2:]

        with np.load(path) as data:
            depth = data["depth"]

        scales = []

        for i in range(len(gt)):

            pred = lift_tracks(
                uv[i:i + 1],
                visible[i:i + 1],
                depth[i:i + 1],
                k[None, :]
            )[0]

            valid = (
                visible[i]
                & np.isfinite(pred[:, 2])
                & np.isfinite(gt[i, :, 2])
                & (pred[:, 2] > 0)
                & (gt[i, :, 2] > 0)
                & (uv[i, :, 0] >= 0)
                & (uv[i, :, 0] <= w - 1)
                & (uv[i, :, 1] >= 0)
                & (uv[i, :, 1] <= h - 1)
            )

            if valid.any():
                ratio = gt[i, valid, 2] / pred[valid, 2]
                scales.append(np.median(ratio))

        if not scales:
            print(f"No valid depth: {name}")
            continue

        scales = np.array(scales)

        print(name)
        print("Valid frames:", len(scales), "/", len(gt))
        print("Mean scale:", scales.mean())
        print("Scale std:", scales.std())
        print("Relative variation:", scales.std() / scales.mean())


if __name__ == "__main__":
    main()