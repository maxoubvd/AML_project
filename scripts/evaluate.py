import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from src.datasets.tapvid import load_tapvid
from src.datasets.tapvid3d import load_tapvid3d
from src.evaluation.metrics import evaluate_2d, evaluate_3d


def _static_2d():
    from src.tracking.base import StaticTracker2D
    return StaticTracker2D()


def _static_3d():
    from src.tracking.base import StaticTracker3D
    return StaticTracker3D()


def _d4rt():
    from src.tracking.d4rt import D4RT
    return D4RT()


def _cotracker3():
    from src.tracking.cotracker import CoTracker3
    return CoTracker3()


def _lk():
    from src.models.baselines.lk import LKTracker
    return LKTracker()


def _dino_sim():
    from src.models.baselines.dino_similarity import DinoSimilarityTracker
    return DinoSimilarityTracker()


def _dino_proto():
    from src.models.baselines.dino_prototype import DinoPrototypeTracker
    return DinoPrototypeTracker()


def _lk_dino():
    from src.models.baselines.lk_dino import LKDinoTracker
    return LKDinoTracker()


def _dino_cv():
    from src.models.baselines.dino_cv import DinoConstantVelocityTracker
    return DinoConstantVelocityTracker()


def _vggt_gt2d():
    from src.tracking.gt_depth_lifting import GT2DDepthLifting
    return GT2DDepthLifting("vggt")


def _depth_anything_gt2d():
    from src.tracking.gt_depth_lifting import GT2DDepthLifting
    return GT2DDepthLifting("depth_anything")


def _vggt_3d(checkpoint_dir, intrinsics_source="dataset"):
    from src.tracking.vggt_3d import VGGT3DTracker
    return VGGT3DTracker(
        checkpoint_dir=checkpoint_dir, intrinsics_source=intrinsics_source
    )


def _lifted_3d(tracker_name, intrinsics_source="dataset"):
    from src.models.depth.vggt_depth import VGGTDepth
    from src.tracking.lifted import Lifted3D

    if tracker_name == "lk_depth":
        from src.models.baselines.lk import LKTracker
        tracker = LKTracker()
    elif tracker_name == "dino_sim_depth":
        from src.models.baselines.dino_similarity import DinoSimilarityTracker
        tracker = DinoSimilarityTracker()
    elif tracker_name == "lk_dino_depth":
        from src.models.baselines.lk_dino import LKDinoTracker
        tracker = LKDinoTracker()
    elif tracker_name == "cotracker3_depth":
        from src.tracking.cotracker import CoTracker3
        tracker = CoTracker3()
    else:
        raise ValueError(f"Unknown lifted 3D tracker: {tracker_name}")

    return Lifted3D(tracker, VGGTDepth(), intrinsics_source=intrinsics_source)


def _lk_depth():
    return _lifted_3d("lk_depth")


def _dino_sim_depth():
    return _lifted_3d("dino_sim_depth")


def _lk_dino_depth():
    return _lifted_3d("lk_dino_depth")


def _cotracker3_depth():
    return _lifted_3d("cotracker3_depth")


# Ablation: lift with VGGT's predicted intrinsics instead of the dataset's
# (see results/3d/intrinsics_diagnosis.md).
def _cotracker3_depth_vggt_k():
    return _lifted_3d("cotracker3_depth", intrinsics_source="estimated")


def _vggt_3d_vggt_k(checkpoint_dir):
    return _vggt_3d(checkpoint_dir, intrinsics_source="estimated")


def _dino_cv_3d():
    from src.tracking.dino_cv_3d import DinoConstantVelocity3DTracker
    return DinoConstantVelocity3DTracker()


# Tracker registry: name -> factory. Imports are lazy so that a tracker's
# dependencies (torch.hub, DINOv3, VGGT, ...) load only when it is used.
# To add a tracker, add one line here. A tracker that needs the whole
# sample (e.g. an oracle that reads the GT) sets `needs_sample = True`
# and implements `track_sample(sample)`.
TRACKERS = {
    "2d": {
        "static": _static_2d,
        "cotracker3": _cotracker3,
        "lk": _lk,
        "dino_sim": _dino_sim,
        "dino_proto": _dino_proto,
        "lk_dino": _lk_dino,
        "dino_cv": _dino_cv,
    },
    "3d": {
        "static": _static_3d,
        "d4rt": _d4rt,
        # Depth upper bounds (GT 2D tracks + cached estimated depth)
        "vggt_gt2d": _vggt_gt2d,
        "depth_anything_gt2d": _depth_anything_gt2d,
        "vggt_3d": _vggt_3d,
        "lk_depth": _lk_depth,
        "dino_sim_depth": _dino_sim_depth,
        "dino_cv_3d": _dino_cv_3d,
        "lk_dino_depth": _lk_dino_depth,
        "cotracker3_depth": _cotracker3_depth,
        # Ablations with VGGT's predicted intrinsics
        "cotracker3_depth_vggt_k": _cotracker3_depth_vggt_k,
        "vggt_3d_vggt_k": _vggt_3d_vggt_k,
    },
}


def load_saved_predictions(sample, folder):
    """Load raw 3D predictions only when their sample metadata matches."""
    path = Path(folder) / f"{sample['name']}_predictions.npz"
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        for key in ["queries", "gt_tracks", "gt_visible", "intrinsics"]:
            if (
                data[key].shape != sample[key].shape
                or not np.allclose(data[key], sample[key], equal_nan=True)
            ):
                raise ValueError(f"{sample['name']}: mismatch in {key}")

        tracks = data["tracks"]
        visible = data["visible"].astype(bool)

    if tracks.shape != sample["gt_tracks"].shape:
        raise ValueError("Invalid prediction shape")
    if visible.shape != sample["gt_visible"].shape:
        raise ValueError("Invalid visibility shape")

    return tracks, visible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["2d", "3d"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", default=None)
    parser.add_argument(
        "--checkpoint-dir",
        default="results/checkpoints/vggt_3d",
        help="VGGT group checkpoints; use the same path to resume",
    )
    all_names = sorted({"gt"} | {n for task in TRACKERS.values() for n in task})
    parser.add_argument("--tracker", choices=all_names, default="static")
    parser.add_argument(
        "--predictions-dir", default=None,
        help="Evaluate saved raw 3D predictions without inference"
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.tracker != "gt" and args.tracker not in TRACKERS[args.task]:
        parser.error(f"Tracker '{args.tracker}' is not available for the {args.task} task")

    if args.predictions_dir and (args.task != "3d" or args.tracker == "gt"):
        parser.error("Saved predictions require a 3D tracker")

    # Select dataset and tracker
    if args.task == "2d":
        samples = load_tapvid(args.data, args.subset)
        evaluate = evaluate_2d
    else:
        samples = load_tapvid3d(args.data, args.subset)
        evaluate = evaluate_3d

    if args.tracker == "gt" or args.predictions_dir:
        tracker = None
    elif args.tracker == "vggt_3d":
        tracker = _vggt_3d(args.checkpoint_dir)
    elif args.tracker == "vggt_3d_vggt_k":
        tracker = _vggt_3d_vggt_k(args.checkpoint_dir)
    else:
        tracker = TRACKERS[args.task][args.tracker]()

    intrinsics_source = None
    if args.task == "3d":
        intrinsics_source = (
            "saved_predictions"
            if args.predictions_dir
            else getattr(tracker, "intrinsics_source", "not_applicable")
        )
    results = []
    seen = set()

    # Evaluate each sequence
    for sample in samples:

        name = sample["name"]
        if name in seen:
            raise ValueError(f"Duplicate sequence: {name}")
        seen.add(name)

        if args.predictions_dir:
            tracks, visible = load_saved_predictions(sample, args.predictions_dir)

        elif args.tracker == "gt":
            tracks = sample["gt_tracks"]
            visible = sample["gt_visible"]

        elif getattr(tracker, "needs_sample", False):
            tracks, visible = tracker.track_sample(sample)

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
        result = {"name": sample["name"], **scores}
        if intrinsics_source is not None:
            result["intrinsics_source"] = intrinsics_source
        results.append(result)
        print(sample["name"], scores)

    if not results:
        raise ValueError("No sequences found")

    if args.subset:
        expected = set(Path(args.subset).read_text().split())
        if seen != expected:
            raise ValueError(f"Missing sequences: {expected - seen}")

    # Calculate mean scores
    df = pd.DataFrame(results)
    mean = df.mean(numeric_only=True)
    df.loc[len(df)] = {"name": "mean", **mean.to_dict()}

    # Keep subset-specific filenames and distinguish cached evaluations.
    stem = args.tracker if args.subset is None else f"{args.tracker}_{Path(args.subset).stem}"
    if args.predictions_dir:
        stem += "_saved"
    output = Path(args.output) if args.output else Path("results") / args.task / f"{stem}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(mean)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
