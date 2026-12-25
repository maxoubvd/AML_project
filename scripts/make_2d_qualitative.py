"""Q5 figure: the predictions of every 2D tracker on the same DAVIS sample.

One row per tracker, one column per selected frame. Each point keeps the
same colour in every panel. The ground truth is drawn as a hollow circle,
the prediction as a filled dot joined to its ground truth by a line, so
the length of the line is the error. A prediction marked occluded is
drawn as a cross. Points whose ground truth is occluded in a frame are
not drawn in that frame. The AJ / APD / OA in each row title come from
`src.evaluation.metrics.evaluate_2d` on all points of the sequence, the
same code as `scripts/evaluate.py`.

Predictions are stored per tracker in
`<predictions-dir>/<tracker>/<sequence>.npz` (`tracks` (T, N, 2) in
pixels, `visible` (T, N)) and reused when present. A tracker registered in
`scripts/evaluate.py` is run when its file is missing. A tracker that is
not registered on this branch (e.g. VGGT or D4RT before their branches
are merged) needs its file to be produced elsewhere with the same queries
(the query-first protocol of `src.datasets.tapvid`): this script checks
the shapes and stops otherwise.

Example:
    python -m scripts.make_2d_qualitative \
        --data data/tapvid_davis/tapvid_davis/tapvid_davis.pkl \
        --sequence dance-twirl \
        --trackers lk,dino_sim,dino_proto,lk_dino,dino_cv,cotracker3,d4rt
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from src.datasets.tapvid import load_tapvid
from src.evaluation.metrics import evaluate_2d


LABELS = {
    "gt": "Ground truth",
    "static": "Static",
    "lk": "LK",
    "dino_sim": "DINOv3 similarity",
    "dino_proto": "DINOv3 prototype",
    "lk_dino": "LK + DINOv3",
    "dino_cv": "DINOv3 + constant velocity",
    "cotracker3": "CoTracker3",
    "vggt": "VGGT",
    "d4rt": "D4RT",
}


def load_sample(data, sequence):
    """Return the query-first sample of one DAVIS sequence."""
    with tempfile.TemporaryDirectory() as tmp:
        subset = Path(tmp) / "subset.txt"
        subset.write_text(sequence + "\n")
        return next(load_tapvid(data, subset))


def get_predictions(name, sample, folder):
    """Load the cached predictions of one tracker, or run it and cache them."""
    path = Path(folder) / name / f"{sample['name']}.npz"
    shape = sample["gt_tracks"].shape

    if path.is_file():
        with np.load(path) as data:
            tracks = data["tracks"].astype(np.float64)
            visible = data["visible"].astype(bool)
    elif name == "gt":
        return sample["gt_tracks"], sample["gt_visible"]
    else:
        from scripts.evaluate import TRACKERS

        if name not in TRACKERS["2d"]:
            raise FileNotFoundError(
                f"{path} is missing and '{name}' is not a registered 2D "
                "tracker on this branch: produce the file elsewhere"
            )
        tracker = TRACKERS["2d"][name]()
        tracks, visible = tracker.track(sample["video"], sample["queries"])
        tracks = np.asarray(tracks, dtype=np.float64)
        visible = np.asarray(visible, dtype=bool)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, tracks=tracks, visible=visible)

    if tracks.shape != shape or visible.shape != shape[:2]:
        raise ValueError(
            f"{path}: shapes {tracks.shape} / {visible.shape} do not match "
            f"the sample {shape}; were the same queries used?"
        )
    return tracks, visible


def select_points(sample, count, seed):
    """Pick points queried at the first frame, spread over the image.

    Points visible at frame 0 are binned on a coarse grid and one point is
    drawn per occupied cell, so the selection is not concentrated on the
    largest object. Falls back to all points if too few start at frame 0.
    """
    rng = np.random.default_rng(seed)
    queries = sample["queries"]
    candidates = np.flatnonzero(queries[:, 0] == 0)
    if len(candidates) < count:
        candidates = np.arange(len(queries))

    _, h, w, _ = sample["video"].shape
    cells = (
        np.floor(queries[candidates, 2] / h * 4).astype(int) * 4
        + np.floor(queries[candidates, 1] / w * 4).astype(int)
    )
    picked = []
    for cell in rng.permutation(np.unique(cells)):
        picked.append(rng.choice(candidates[cells == cell]))
    rest = np.setdiff1d(candidates, picked)
    picked += list(rng.permutation(rest)[: max(0, count - len(picked))])
    return np.sort(np.array(picked[:count]))


def select_frames(sample, points, count):
    """Evenly spaced frames from the first query frame to the last frame."""
    start = int(sample["queries"][points, 0].min())
    return np.linspace(start, len(sample["video"]) - 1, count).round().astype(int)


def draw(sample, rows, points, frames, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, h, w, _ = sample["video"].shape
    colours = plt.cm.hsv(np.linspace(0, 1, len(points), endpoint=False))
    gt, gt_visible = sample["gt_tracks"], sample["gt_visible"]

    fig, axes = plt.subplots(
        len(rows), len(frames),
        figsize=(3.2 * len(frames), 3.2 * len(frames) * h / w / len(frames) * len(rows) + 0.4 * len(rows)),
        squeeze=False,
    )
    for r, (name, tracks, visible, scores) in enumerate(rows):
        for c, t in enumerate(frames):
            ax = axes[r, c]
            ax.imshow(sample["video"][t])
            ax.set_xticks([])
            ax.set_yticks([])
            for colour, n in zip(colours, points):
                if not gt_visible[t, n]:
                    continue
                gx, gy = gt[t, n]
                ax.scatter(gx, gy, s=40, facecolors="none", edgecolors="white", linewidths=1.6)
                ax.scatter(gx, gy, s=40, facecolors="none", edgecolors=colour, linewidths=0.8)
                if name == "gt":
                    continue
                px, py = tracks[t, n]
                ax.plot([gx, px], [gy, py], color=colour, linewidth=1.0)
                if visible[t, n]:
                    ax.scatter(px, py, s=14, color=colour, edgecolors="black", linewidths=0.4)
                else:
                    ax.scatter(px, py, s=22, color=colour, marker="x", linewidths=1.2)
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            if r == 0:
                ax.set_title(f"frame {t}", fontsize=9)
        label = LABELS.get(name, name)
        if scores is not None:
            label += f"\nAJ {scores['AJ']:.2f}  APD {scores['APD']:.2f}  OA {scores['OA']:.2f}"
        axes[r, 0].set_ylabel(label, fontsize=8)

    fig.suptitle(
        f"DAVIS {sample['name']}: {len(points)} of {gt.shape[1]} points. "
        "Hollow circle = GT, dot = prediction, x = predicted occluded, line = error",
        fontsize=9,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="tapvid_davis.pkl")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--trackers", required=True, help="comma-separated, in row order")
    parser.add_argument("--predictions-dir", default="cache/predictions/2d")
    parser.add_argument("--points", type=int, default=12)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    sample = load_sample(args.data, args.sequence)
    points = select_points(sample, args.points, args.seed)
    frames = select_frames(sample, points, args.frames)

    rows = [("gt", None, None, None)]
    for name in args.trackers.split(","):
        tracks, visible = get_predictions(name, sample, args.predictions_dir)
        scores = evaluate_2d(sample, tracks, visible)
        print(name, {k: round(v, 3) for k, v in scores.items()})
        rows.append((name, tracks, visible, scores))

    output = Path(args.output or f"results/2d/q5_{args.sequence}.png")
    draw(sample, rows, points, frames, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
