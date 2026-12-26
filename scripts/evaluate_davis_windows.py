"""Evaluate all 2D trackers on frozen DAVIS windows using matched passes."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate import TRACKERS
from src.datasets.selection import load_selection
from src.evaluation.metrics import evaluate_2d
from src.tracking.comparison import MODES, run_passes


DEFAULT_TRACKERS = [
    "static",
    "lk",
    "dino_sim",
    "dino_proto",
    "lk_dino",
    "dino_cv",
    "cotracker3",
    "vggt",
    "d4rt",
]

COLUMNS = [
    "tracker", "mode", "window_id", "sequence",
    "start", "end", "points", "frames",
    "status", "AJ", "APD", "OA", "runtime_s", "error",
]


def atomic_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix=path.stem + "_",
        dir=path.parent,
        delete=False,
    ) as f:
        tmp = Path(f.name)

    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_outputs(rows, output):
    df = pd.DataFrame(rows, columns=COLUMNS)
    atomic_csv(df, output)

    successful = df[df["status"] == "success"].copy()
    if not successful.empty:
        for col in ["AJ", "APD", "OA", "runtime_s"]:
            successful[col] = pd.to_numeric(successful[col], errors="coerce")

        summary = (
            successful.groupby(["tracker", "mode"])
            .agg(
                windows=("window_id", "nunique"),
                AJ=("AJ", "mean"),
                APD=("APD", "mean"),
                OA=("OA", "mean"),
                mean_runtime_s=("runtime_s", "mean"),
            )
            .reset_index()
        )
    else:
        summary = pd.DataFrame(
            columns=["tracker", "mode", "windows", "AJ", "APD", "OA",
                     "mean_runtime_s"]
        )

    summary_path = Path(output).with_name(
        Path(output).stem + "_summary.csv"
    )
    atomic_csv(summary, summary_path)
    return summary_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection-dir",
        default="data/selections/davis_q6",
    )
    parser.add_argument(
        "--trackers",
        nargs="+",
        choices=DEFAULT_TRACKERS,
        default=DEFAULT_TRACKERS,
    )
    parser.add_argument("--mode", choices=MODES, default="matched")
    parser.add_argument(
        "--output",
        default="results/2d/q6_davis_windows.csv",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry windows previously recorded as failed.",
    )
    args = parser.parse_args()

    selection_dir = Path(args.selection_dir)
    files = sorted(selection_dir.glob("*.npz"))

    if not files:
        raise FileNotFoundError(
            f"No frozen selections found in {selection_dir}"
        )

    # Load and validate all frozen selections before starting inference.
    samples = [load_selection(path) for path in files]
    print(f"Loaded {len(samples)} frozen windows.")
    print(f"Comparison mode: {args.mode}")
    print(f"Trackers: {', '.join(args.trackers)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        existing = pd.read_csv(output).to_dict("records")
    else:
        existing = []

    # Preserve results from other trackers and modes.
    rows = [
        {key: row.get(key) for key in COLUMNS}
        for row in existing
    ]

    completed = {
        (row["tracker"], row["mode"], row["window_id"]): row["status"]
        for row in rows
    }

    for tracker_name in args.trackers:
        print(f"\n===== TRACKER: {tracker_name} =====")

        factory = TRACKERS["2d"][tracker_name]

        try:
            tracker = factory()
        except Exception as exc:
            print(f"Could not initialize {tracker_name}: {exc}")
            for sample in samples:
                key = (tracker_name, args.mode, sample["window_id"])
                if key in completed:
                    continue
                rows.append({
                    "tracker": tracker_name,
                    "mode": args.mode,
                    "window_id": sample["window_id"],
                    "sequence": sample["name"],
                    "start": int(sample["frame_indices"][0]),
                    "end": int(sample["frame_indices"][-1]),
                    "points": len(sample["queries"]),
                    "frames": len(sample["video"]),
                    "status": "failed",
                    "error": repr(exc),
                })
            save_outputs(rows, output)
            continue

        for index, sample in enumerate(samples, 1):
            window_id = sample["window_id"]
            key = (tracker_name, args.mode, window_id)

            previous_status = completed.get(key)
            if previous_status == "success":
                continue
            if previous_status == "failed" and not args.retry_failed:
                continue

            start_time = time.perf_counter()

            row = {
                "tracker": tracker_name,
                "mode": args.mode,
                "window_id": window_id,
                "sequence": sample["name"],
                "start": int(sample["frame_indices"][0]),
                "end": int(sample["frame_indices"][-1]),
                "points": len(sample["queries"]),
                "frames": len(sample["video"]),
            }

            try:
                video = sample["video"]

                def track_pass(start, local_queries):
                    tracks, visible = tracker.track(
                        video[start:], local_queries
                    )
                    return (
                        np.asarray(tracks, dtype=np.float32),
                        np.asarray(visible, dtype=bool),
                    )

                tracks, visible = run_passes(
                    len(video),
                    sample["queries"],
                    track_pass,
                    mode=args.mode,
                )

                scores = evaluate_2d(sample, tracks, visible)

                row.update({
                    "status": "success",
                    "AJ": scores["AJ"],
                    "APD": scores["APD"],
                    "OA": scores["OA"],
                    "runtime_s": time.perf_counter() - start_time,
                    "error": "",
                })

                print(
                    f"[{index}/{len(samples)}] {window_id}: "
                    f"AJ={scores['AJ']:.4f} "
                    f"APD={scores['APD']:.4f} "
                    f"OA={scores['OA']:.4f}"
                )

            except Exception as exc:
                row.update({
                    "status": "failed",
                    "runtime_s": time.perf_counter() - start_time,
                    "error": repr(exc),
                })
                print(f"[{index}/{len(samples)}] {window_id}: FAILED: {exc}")

            # Replace a previous failed row when retrying.
            rows = [
                old for old in rows
                if not (
                    old["tracker"] == tracker_name
                    and old["mode"] == args.mode
                    and old["window_id"] == window_id
                )
            ]
            rows.append(row)
            completed[key] = row["status"]

            # Checkpoint after every window.
            summary_path = save_outputs(rows, output)

        del tracker

    summary_path = save_outputs(rows, output)

    print("\n===== FINISHED =====")
    print(f"Detailed results: {output}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
