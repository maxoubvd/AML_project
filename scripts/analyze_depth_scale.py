import argparse
import numpy as np

from pathlib import Path
from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import lift_tracks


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

        gt = sample["gt_tracks"]
        visible = sample["gt_visible"]
        k = sample["intrinsics"]

        with np.errstate(divide="ignore", invalid="ignore"):
            uv = gt[..., :2] / gt[..., 2:3]
            uv = uv * k[:2] + k[2:]

        with np.load(path) as data:
            pred = lift_tracks(
                uv, visible, data["depth"],
                np.tile(k, (len(gt), 1))
            )

        scales = []

        for i in range(len(gt)):
            valid = (
                visible[i]
                & np.isfinite(pred[i, :, 2])
                & np.isfinite(gt[i, :, 2])
                & (pred[i, :, 2] > 0)
                & (gt[i, :, 2] > 0)
            )

            if valid.any():
                ratio = gt[i, valid, 2] / pred[i, valid, 2]
                scales.append(np.median(ratio))

        if not scales:
            print(f"No valid depth: {name}")
            continue

        scales = np.array(scales)

        print(name)
        print("Mean scale:", scales.mean())
        print("Scale std:", scales.std())
        print("Relative variation:", scales.std() / scales.mean())


if __name__ == "__main__":
    main()