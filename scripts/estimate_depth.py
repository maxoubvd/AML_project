import argparse

from src.datasets.tapvid3d import load_tapvid3d
from src.models.depth.cache import estimate_cached


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["vggt", "depth_anything"],
        required=True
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

    if args.model == "vggt":
        from src.models.depth.vggt_depth import VGGTDepth
        estimator = VGGTDepth()
    else:
        from src.models.depth.depth_anything import DepthAnything
        estimator = DepthAnything()

    for sample in load_tapvid3d(args.data, args.subset):
        name = sample["name"]

        print(f"Processing {name}", flush=True)

        result = estimate_cached(
            estimator, sample["video"], name
        )

        for key, value in result.items():
            print(f"{key}: {value.shape}")

        print(f"Completed: {name}", flush=True)


if __name__ == "__main__":
    main()