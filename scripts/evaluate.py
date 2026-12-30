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

def _d4rt_2d():
    from src.tracking.d4rt import D4RTTracker2D
    return D4RTTracker2D()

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


def _vggt():
    from src.tracking.vggt import VGGTTracker2D
    return VGGTTracker2D()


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


def _d4rt_finetuned(task, run=None):
    """Step 4 extension: in-process D4RT, stock (run=None) or with a trained decoder.

    Checkpoints come from scripts/train_d4rt_lora.py, in checkpoints/d4rt_lora/<run>.pt.
    """
    def factory():
        from src.tracking.d4rt_lora import CHECKPOINTS, D4RTFinetuned2D, D4RTFinetuned3D
        cls = D4RTFinetuned2D if task == "2d" else D4RTFinetuned3D
        return cls(None if run is None else CHECKPOINTS / f"{run}.pt")
    return factory


def _d4rt_dataset_k():
    from src.tracking.d4rt_lora import D4RTDatasetIntrinsics3D
    return D4RTDatasetIntrinsics3D()


# Tracker registry: name -> factory. Imports are lazy so that a tracker's
# dependencies (torch.hub, DINOv3, VGGT, ...) load only when it is used.
# To add a tracker, add one line here. A tracker that needs the whole
# sample (e.g. an oracle that reads the GT) sets `needs_sample = True`
# and implements `track_sample(sample)`.
TRACKERS = {
    "2d": {
        "static": _static_2d,
        "d4rt": _d4rt_2d,
        "cotracker3": _cotracker3,
        "vggt": _vggt,
        "lk": _lk,
        "dino_sim": _dino_sim,
        "dino_proto": _dino_proto,
        "lk_dino": _lk_dino,
        "dino_cv": _dino_cv,
        # Step 4 extension (control row, then the fine-tuned decoders)
        "d4rt_stock": _d4rt_finetuned("2d"),
        "d4rt_heads": _d4rt_finetuned("2d", "heads"),
        "d4rt_lora_r8": _d4rt_finetuned("2d", "lora_r8"),
        "d4rt_lora_r16": _d4rt_finetuned("2d", "lora_r16"),
        "d4rt_lora_r8_long": _d4rt_finetuned("2d", "lora_r8_long"),  # training-length ablation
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
        # Stock D4RT lifted with the dataset intrinsics, like the "+ depth" rows
        "d4rt_dataset_k": _d4rt_dataset_k,
        # Step 4 extension: 3D cost of the 2D fine-tune
        "d4rt_stock": _d4rt_finetuned("3d"),
        "d4rt_lora_r8": _d4rt_finetuned("3d", "lora_r8"),
        "d4rt_lora_r16": _d4rt_finetuned("3d", "lora_r16"),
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
    parser.add_argument("--windows", type=Path, help="2D DAVIS clip manifest, with a shared query policy")
    parser.add_argument(
        "--checkpoint-dir",
        default="results/checkpoints/vggt_3d",
        help="VGGT group checkpoints; use the same path to resume",
    )
    all_names = sorted({"gt"} | {n for task in TRACKERS.values() for n in task})
    parser.add_argument("--tracker", choices=all_names, default="static")
    parser.add_argument(
        "--predictions-dir", default=None,
        help="Score saved predictions without inference (2D requires --windows)"
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--resume", action="store_true",
        help="Write each sequence's scores to <output>.partial.csv as soon as they are "
             "computed and skip the sequences already there, so a long run can be "
             "stopped and restarted"
    )
    args = parser.parse_args()

    if args.tracker != "gt" and args.tracker not in TRACKERS[args.task]:
        parser.error(f"Tracker '{args.tracker}' is not available for the {args.task} task")

    if args.windows is not None and args.task != '2d':
        parser.error('--windows is only supported for 2D DAVIS')
    if args.predictions_dir and (args.tracker == 'gt' or (args.task == '2d' and args.windows is None)):
        parser.error('Saved predictions require a tracker other than GT; for 2D, pass --windows')

    saved_2d = None
    if args.task == '2d' and args.predictions_dir:
        from src.evaluation.predictions import index_2d_predictions, load_2d_for_sample
        saved_2d = index_2d_predictions(args.predictions_dir, args.tracker)

    # Select dataset and tracker
    if args.task == "2d":
        samples = load_tapvid(args.data, args.subset, windows_file=args.windows)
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

    # Keep subset-specific filenames and distinguish cached evaluations.
    stem = args.tracker if args.subset is None else f"{args.tracker}_{Path(args.subset).stem}"
    if args.windows is not None:
        stem += f"_{args.windows.stem}"
    if args.predictions_dir:
        stem += "_saved"
    output = Path(args.output) if args.output else Path("results") / args.task / f"{stem}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.csv")

    results = []
    seen = set()
    if args.resume and partial.exists():
        results = pd.read_csv(partial).to_dict("records")
        print(f"Resuming: {len(results)} sequences already in {partial}")
    done = {row["name"] for row in results}
    sequences = set()

    # Evaluate each sequence or manifest clip
    for sample in samples:

        sequence = sample['name']
        name = sample['window_id'] if args.windows is not None else sequence
        if name in seen:
            raise ValueError(f'Duplicate sample: {name}')
        seen.add(name)
        sequences.add(sequence)
        if name in done:
            continue

        if saved_2d is not None:
            tracks, visible = load_2d_for_sample(sample, saved_2d)

        elif args.predictions_dir:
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
        row = {'name': name}
        if getattr(tracker, 'intrinsics_source', None):
            # make_3d_table.py checks which intrinsics lifted the tracks.
            row['intrinsics_source'] = tracker.intrinsics_source
        if args.windows is not None:
            row['sequence'] = sequence
        results.append({**row, **scores})
        print(name, scores, flush=True)
        if args.resume:
            pd.DataFrame(results).to_csv(partial, index=False)

    if not results:
        raise ValueError("No sequences found")

    if args.subset:
        expected = set(Path(args.subset).read_text().split())
        if sequences != expected:
            raise ValueError(f'Missing sequences: {expected - sequences}')

    # Calculate mean scores
    df = pd.DataFrame(results)
    # Multiple clips from the same source video do not increase its weight.
    mean = (df.groupby('sequence').mean(numeric_only=True).mean() if args.windows is not None
            else df.mean(numeric_only=True))
    df.loc[len(df)] = {"name": "mean", **mean.to_dict()}

    df.to_csv(output, index=False)
    if args.resume and partial.exists():
        partial.unlink()
    print(mean)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
