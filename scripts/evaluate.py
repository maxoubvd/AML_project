import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["2d", "3d"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--windows", type=Path, help="DAVIS JSON manifest with length, stride, and per-sequence starts")
    parser.add_argument(
        "--query-points", choices=["first-visible", "first-frame"],
        help="2D DAVIS: query each point at first visibility (default), or keep only points visible on the first selected frame",
    )
    parser.add_argument("--output", type=Path, help="CSV output path; required with --windows")
    parser.add_argument("--tracker", choices=["static", "gt", "cotracker3", "vggt"], default="static")
    parser.add_argument("--cotracker-mode", choices=["matched", "standard-offline", "suffix-all", "whole-group"],
                        help="Default: matched with --windows, standard-offline otherwise. Explicit modes require --output.")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="VGGT inference device (default: cuda)")
    parser.add_argument("--vggt-root", type=Path, help="VGGT checkout (default: sibling vggt directory)")
    parser.add_argument("--checkpoint", type=Path, help="VGGT checkpoint (default: cached model.pt)")
    args = parser.parse_args()
    if args.task == "3d" and args.tracker in {"cotracker3", "vggt"}:
        parser.error(f"{args.tracker} only supports 2D tracking")
    if args.tracker != "vggt" and any(option is not None for option in (args.device, args.vggt_root, args.checkpoint)):
        parser.error("--device, --vggt-root and --checkpoint require --tracker vggt")
    if args.cotracker_mode is not None and (args.tracker != "cotracker3" or args.output is None):
        parser.error("--cotracker-mode requires --tracker cotracker3 and --output")
    if args.windows is not None and args.task != "2d":
        parser.error("--windows only supports 2D DAVIS evaluation")
    if args.query_points is not None and args.task != "2d":
        parser.error("--query-points only supports 2D DAVIS evaluation")
    if args.windows is not None and args.output is None:
        parser.error("--windows requires --output to keep windowed and full-video scores separate")

    import pandas as pd
    from src.datasets.tapvid import load_tapvid
    from src.datasets.tapvid3d import load_tapvid3d
    from src.evaluation.metrics import evaluate_2d, evaluate_3d
    from src.tracking.base import StaticTracker2D, StaticTracker3D
    from src.tracking.comparison import track_cotracker_clip

    if args.task == "2d":
        samples = load_tapvid(
            args.data, args.subset, windows_file=args.windows,
            query_points=args.query_points or "first-visible",
        )

        if args.tracker == "vggt":
            from src.tracking.vggt import VGGTTracker2D

            tracker = VGGTTracker2D(args.device or "cuda", args.vggt_root, args.checkpoint)
        elif args.tracker == "cotracker3":
            from src.tracking.cotracker import CoTracker3

            tracker = CoTracker3()
        else:
            tracker = StaticTracker2D()

        evaluate = evaluate_2d

    else:
        samples = load_tapvid3d(args.data, args.subset)
        tracker = StaticTracker3D()
        evaluate = evaluate_3d

    results = []

    # Evaluate each sequence
    for sample in samples:

        if args.tracker == "gt":
            tracks = sample["gt_tracks"]
            visible = sample["gt_visible"]

        elif args.task == "2d":
            video, queries = sample["video"], sample["queries"]
            if args.tracker == "cotracker3":
                mode = args.cotracker_mode or ("matched" if args.windows is not None else "standard-offline")
                tracks, visible = track_cotracker_clip(tracker, sample, mode)
            else:
                tracks, visible = tracker.track(video, queries)

        else:
            tracks, visible = tracker.track(
                sample["video"], sample["queries"],
                sample["intrinsics"]
            )

        scores = evaluate(sample, tracks, visible)
        label = sample.get("window_id", sample["name"])
        results.append({"name": label, **scores})
        print(label, scores)

    if not results:
        raise ValueError("No sequences found")

    # Calculate mean scores
    df = pd.DataFrame(results)
    mean = df.mean(numeric_only=True)
    df.loc[len(df)] = {"name": "mean", **mean.to_dict()}

    # Save results
    output = args.output or Path("results") / args.task / f"{args.tracker}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(mean)


if __name__ == "__main__":
    main()