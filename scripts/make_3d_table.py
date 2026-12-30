"""Assemble the Q10 TAPVid-3D table from existing evaluation CSVs."""

import argparse
import csv
from pathlib import Path


METRICS = ("3D-AJ", "APD_3D", "OA")
# Each cell comes from the first file that has the sequence. A full
# <tracker>_tapvid3d_test.csv (dataset intrinsics) takes precedence over the
# juggle_5-only rerun. The *_vggt_k_* files hold the first runs, which lifted
# with VGGT's predicted intrinsics (see results/3d/intrinsics_diagnosis.md).
# Candidate pairs specify the required intrinsics provenance; None is reserved
# for trusted, explicitly named legacy results that predate the provenance column.
METHODS = (
    (
        "lk_depth",
        "LK + VGGT depth",
        (
            ("lk_depth_tapvid3d_test.csv", "dataset"),
            ("lk_depth_vggt_juggle_5.csv", None),
            ("adt_apartment/lk_depth.csv", "dataset"),
        ),
    ),
    (
        "dino_sim_depth",
        "DINOv3 similarity + VGGT depth",
        (
            ("dino_sim_depth_tapvid3d_test.csv", "dataset"),
            ("dino_sim_depth_vggt_juggle_5.csv", None),
            ("adt_apartment/dino_sim_depth.csv", "dataset"),
        ),
    ),
    (
        "dino_cv_3d",
        "DINOv3 + VGGT depth + 3D constant velocity",
        (
            ("dino_cv_3d_tapvid3d_test.csv", "dataset"),
            ("dino_cv_3d_vggt_juggle_5.csv", None),
            ("adt_apartment/dino_cv_3d.csv", "dataset"),
        ),
    ),
    (
        "lk_dino_depth",
        "LK + DINOv3 + VGGT depth",
        (
            ("lk_dino_depth_tapvid3d_test.csv", "dataset"),
            ("lk_dino_depth_vggt_juggle_5.csv", None),
            ("adt_apartment/lk_dino_depth.csv", "dataset"),
        ),
    ),
    (
        "cotracker3_depth",
        "CoTracker3 + VGGT depth",
        (
            ("cotracker3_depth_tapvid3d_test.csv", "dataset"),
            ("cotracker3_depth_vggt_juggle_5.csv", None),
            ("adt_apartment/cotracker3_depth.csv", "dataset"),
        ),
    ),
    (
        "vggt_3d",
        "VGGT 3D",
        (
            ("vggt_3d_tapvid3d_test.csv", "dataset"),
            ("vggt_3d_juggle_5.csv", "dataset"),
            ("adt_apartment/vggt_3d.csv", "dataset"),
        ),
    ),
    # juggle_5 can come from the in-process d4rt_stock tracker of feat/extension
    # (same Open-D4RT weights); a full d4rt_tapvid3d_test.csv takes precedence.
    (
        "d4rt",
        "D4RT",
        (
            ("d4rt_tapvid3d_test.csv", None),
            ("d4rt_stock_vggt_juggle_5.csv", None),
            ("adt_apartment/d4rt_stock.csv", None),
        ),
    ),
    # Same D4RT predictions, with the dataset intrinsics instead of its implicit camera.
    (
        "d4rt_dataset_k",
        "D4RT, dataset intrinsics",
        (("d4rt_dataset_k_tapvid3d_test.csv", "dataset"),),
    ),
    # Ablations: lifting with VGGT's predicted intrinsics (default: dataset intrinsics)
    (
        "cotracker3_depth_vggt_k",
        "CoTracker3 + VGGT depth, VGGT intrinsics (ablation)",
        (
            ("cotracker3_depth_vggt_k_tapvid3d_test.csv", None),
            ("adt_apartment/cotracker3_depth_vggt_k.csv", "estimated"),
        ),
    ),
    (
        "vggt_3d_vggt_k",
        "VGGT 3D, VGGT intrinsics (ablation)",
        (("vggt_3d_vggt_k_tapvid3d_test.csv", "estimated"),),
    ),
)


def _read_scores(path, subset_names, expected_intrinsics_source):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing_columns = set(("name", *METRICS)) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"{path} is missing columns: {sorted(missing_columns)}")
        if expected_intrinsics_source is not None and "intrinsics_source" not in (
            reader.fieldnames or ()
        ):
            print(
                f"Ignoring stale evaluation CSV {path}: missing intrinsics_source "
                "provenance"
            )
            return {}

        scores = {}
        seen_sequences = set()
        for row in reader:
            sequence = row["name"]
            if sequence not in subset_names:
                continue
            if sequence in seen_sequences:
                raise ValueError(f"{path} contains duplicate sequence {sequence}")
            seen_sequences.add(sequence)
            if (
                expected_intrinsics_source is not None
                and row["intrinsics_source"] != expected_intrinsics_source
            ):
                print(
                    f"Ignoring stale evaluation row in {path} for {sequence}: "
                    f"expected intrinsics_source={expected_intrinsics_source!r}, "
                    f"got {row['intrinsics_source']!r}"
                )
                continue
            scores[sequence] = {metric: row[metric] for metric in METRICS}
        return scores


def make_table(results_dir, subset_file, output):
    subset_names = subset_file.read_text(encoding="utf-8").split()
    if not subset_names or len(set(subset_names)) != len(subset_names):
        raise ValueError(f"Subset file is empty or contains duplicate names: {subset_file}")

    rows = []
    for tracker, method, candidates in METHODS:
        score_by_sequence = {}
        source_by_sequence = {}
        for filename, expected_intrinsics_source in candidates:
            path = results_dir / filename
            if not path.is_file():
                continue
            for sequence, scores in _read_scores(
                path, set(subset_names), expected_intrinsics_source
            ).items():
                if sequence not in score_by_sequence:
                    score_by_sequence[sequence] = scores
                    source_by_sequence[sequence] = path.name

        for sequence in subset_names:
            scores = score_by_sequence.get(sequence)
            rows.append(
                {
                    "tracker": tracker,
                    "method": method,
                    "sequence": sequence,
                    **(scores or {metric: "" for metric in METRICS}),
                    "status": "complete" if scores else "pending",
                    "source_csv": source_by_sequence.get(sequence, ""),
                }
            )

        complete = len(score_by_sequence) == len(subset_names)
        mean_scores = {}
        if complete:
            for metric in METRICS:
                values = [float(score_by_sequence[name][metric]) for name in subset_names]
                mean_scores[metric] = f"{sum(values) / len(values):.16g}"
        else:
            mean_scores = {metric: "" for metric in METRICS}

        rows.append(
            {
                "tracker": tracker,
                "method": method,
                "sequence": "mean",
                **mean_scores,
                "status": "complete" if complete else "pending",
                "source_csv": "",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("tracker", "method", "sequence", *METRICS, "status", "source_csv")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    pending = sum(row["status"] == "pending" for row in rows)
    print(f"Saved {output}")
    print(f"Rows: {len(rows)}; pending rows: {pending}")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=repo_root / "results" / "3d"
    )
    parser.add_argument(
        "--subset",
        type=Path,
        default=repo_root / "configs" / "subsets" / "tapvid3d_test.txt",
    )
    parser.add_argument(
        "--output", type=Path, default=repo_root / "results" / "3d" / "table.csv"
    )
    args = parser.parse_args()
    make_table(args.results_dir, args.subset, args.output)


if __name__ == "__main__":
    main()
