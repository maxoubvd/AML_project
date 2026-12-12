import csv
import time
from pathlib import Path

import numpy as np
import torch

from src.datasets.tapvid3d import load_tapvid3d
from src.models.depth.vggt_depth import VGGTDepth
from src.tracking.lifting import lift_tracks
from src.evaluation.metrics import evaluate_3d


CONFIGS = [
    (8, 2),
    (12, 3),
    (16, 4),
    (24, 6),
]


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def evaluate_sample(sample, result):
    gt = sample["gt_tracks"]
    visible = sample["gt_visible"]
    k = sample["intrinsics"]

    with np.errstate(divide="ignore", invalid="ignore"):
        tracks_2d = gt[..., :2] / gt[..., 2:3]
        tracks_2d = tracks_2d * k[:2] + k[2:]

    pred = lift_tracks(
        tracks_2d,
        visible,
        result["depth"],
        result["intrinsics"],
    )

    pred_visible = visible & np.isfinite(pred).all(axis=-1)
    pred = np.where(np.isfinite(pred), pred, 0)

    return evaluate_3d(sample, pred, pred_visible)


def main():
    device = "mps"
    output_dir = Path("cache/depth/window_experiments")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "results.csv"

    # One estimator and one model for all configurations.
    estimator = VGGTDepth(
        device=device,
        window=8,
        overlap=2,
    )

    print("Loading VGGT model...")
    estimator._load_model()
    print("Model loaded.")

    rows = []

    # Process one sequence at a time to limit memory usage.
    for sample in load_tapvid3d(
        "data/tapvid3d",
        "configs/subsets/tapvid3d_test.txt",
    ):
        name = sample["name"]
        video = sample["video"]

        print(f"\n{'=' * 60}")
        print(f"Sequence: {name}")
        print(f"Video shape: {video.shape}")

        for window, overlap in CONFIGS:
            estimator.window = window
            estimator.overlap = overlap

            config_name = f"w{window}_o{overlap}"
            config_dir = output_dir / config_name
            config_dir.mkdir(parents=True, exist_ok=True)

            cache_path = config_dir / f"{name}.npz"

            print(f"\nConfiguration: {config_name}")

            synchronize(device)
            start = time.perf_counter()

            result = estimator.estimate(video)

            synchronize(device)
            runtime = time.perf_counter() - start

            np.savez_compressed(cache_path, **result)

            metrics = evaluate_sample(sample, result)

            row = {
                "sequence": name,
                "window": window,
                "overlap": overlap,
                "runtime_seconds": round(runtime, 2),
                **metrics,
            }
            rows.append(row)

            print(f"Runtime: {runtime:.2f} seconds")
            print(f"Metrics: {metrics}")
            print(f"Saved: {cache_path}")

            # Save progress after every configuration.
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sequence",
                        "window",
                        "overlap",
                        "runtime_seconds",
                        "3D-AJ",
                        "APD_3D",
                        "OA",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)

    print(f"\nBenchmark complete. Results: {csv_path}")


if __name__ == "__main__":
    main()
