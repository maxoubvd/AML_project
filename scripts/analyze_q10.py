"""Diagnostics behind the Q9 and Q10 text: where do the 3D errors come from?

Not benchmark rows: the Q10 table (``results/3d/table.csv``) is the result. The
script runs no model. It reads the saved predictions and scores variants where
one ingredient (2D position, visibility, depth) is replaced by the ground truth:

- VGGT 3D: 2D tracks from ``results/checkpoints/vggt_3d``;
- D4RT: raw outputs from ``cache/d4rt_tracks``;
- Q9 behaviour on juggle_5: archives of ``scripts/make_3d_trajectories.py``.

The unmodified VGGT 3D and D4RT predictions must give the Q10 scores again;
otherwise the saved files belong to another run and the script stops.

    python -m scripts.analyze_q10
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.tapvid3d import load_tapvid3d
from src.evaluation.metrics import evaluate_3d
from src.tracking.lifting import lift_tracks

SUBSET = "configs/subsets/tapvid3d_test.txt"
Q9_METHODS = ["lk_depth", "dino_sim_depth", "dino_cv_3d", "lk_dino_depth",
              "cotracker3_depth", "vggt_3d", "d4rt"]
# Distance to the query frame, in frames.
RANGES = [(1, 10), (11, 50), (51, 150), (151, 299)]


def project(points, k):
    """Camera coordinates to pixels, NaN behind the camera."""
    z = np.where(points[..., 2] > 0, points[..., 2], np.nan)
    return np.stack([points[..., 0] / z * k[0] + k[2], points[..., 1] / z * k[1] + k[3]], -1)


def rays(pixels, k):
    """Points at depth 1 seen at ``pixels``."""
    return np.stack([(pixels[..., 0] - k[2]) / k[0], (pixels[..., 1] - k[3]) / k[1],
                     np.ones(pixels.shape[:-1])], -1)


def load_vggt(folder, name, shape):
    tracks, visible = np.zeros((*shape, 2), np.float32), np.zeros(shape, bool)
    covered = np.zeros(shape[1], bool)
    for path in next(Path(folder).glob(f"{name}-*")).glob("group_*.npz"):
        with np.load(path) as group:
            points = group["point_indices"]
            tracks[:, points], visible[:, points] = group["tracks"], group["visible"]
            covered[points] = True
    if not covered.all():
        raise ValueError(f"{name}: VGGT checkpoints are incomplete")
    return tracks, visible


def load_d4rt(folder, shape):
    """The file name is a hash, so the run is found by its shape (then checked by its score)."""
    for path in Path(folder).glob("*.npz"):
        with np.load(path) as saved:
            if saved["tracks_xyz_local"].shape[:2] == shape[::-1]:
                return (saved["tracks_xyz_local"].transpose(1, 0, 2),
                        saved["tracks_uv_norm"].transpose(1, 0, 2),
                        saved["tracks_visibility_logits"].T > 0)
    raise FileNotFoundError(f"No D4RT run of shape {shape} in {folder}")


def breakdown(sample, args, table):
    name, k = sample["name"], np.asarray(sample["intrinsics"], float)
    gt, visible = sample["gt_tracks"], sample["gt_visible"]
    shape, (height, width) = visible.shape, sample["video"].shape[1:3]
    gt_uv = np.nan_to_num(project(gt, k))
    with np.load(Path(args.depth_cache) / f"{name}.npz") as cache:
        depth = cache["depth"]
    dataset_k = np.tile(k, (shape[0], 1))

    def lifted(pixels, shown):
        points = lift_tracks(pixels, shown, depth, dataset_k)
        valid = np.isfinite(points).all(-1) & (points[..., 2] > 0)
        return np.where(np.isfinite(points), points, 0).astype(np.float32), shown & valid

    uv, seen = load_vggt(args.vggt_checkpoints, name, shape)
    xyz, d4rt_uv, d4rt_seen = load_d4rt(args.d4rt_cache, shape)
    d4rt_uv = d4rt_uv * [width - 1, height - 1]
    z = xyz[..., 2:]
    variants = [
        ("vggt_3d", "as in Q10", *lifted(uv, seen)),
        ("vggt_3d", "GT visibility", *lifted(uv, visible)),
        ("vggt_3d", "GT 2D positions", *lifted(gt_uv, seen)),
        ("vggt_3d", "GT 2D positions and visibility", *lifted(gt_uv, visible)),
        ("d4rt", "as in Q10", xyz, d4rt_seen),
        ("d4rt", "GT visibility", xyz, visible),
        ("d4rt", "own 2D output and depth, dataset intrinsics", rays(d4rt_uv, k) * z, d4rt_seen),
        ("d4rt", "GT 2D positions", rays(gt_uv, k) * z, d4rt_seen),
        ("d4rt", "GT depth", xyz / z * np.nan_to_num(gt[..., 2:]), d4rt_seen),
        ("static", "query position, always visible",
         np.broadcast_to(gt[sample["queries"][:, 0].astype(int), np.arange(shape[1])], gt.shape),
         np.ones(shape, bool)),
    ]
    rows = []
    for tracker, variant, points, shown in variants:
        scores = evaluate_3d(sample, np.nan_to_num(points).astype(np.float32), shown)
        rows.append({"sequence": name, "tracker": tracker, "variant": variant, **scores})
        if variant == "as in Q10":
            expected = table.loc[(tracker, name), "3D-AJ"]
            if not np.isclose(scores["3D-AJ"], expected, atol=1e-6):
                raise ValueError(f"{name}, {tracker}: {scores['3D-AJ']} instead of {expected}")

    # 2D error on the 256x256 grid, by distance to the query frame.
    gap = np.abs(np.arange(shape[0])[:, None] - sample["queries"][:, 0][None])
    errors = []
    for tracker, pixels, shown in [("vggt_3d", uv, seen), ("d4rt", d4rt_uv, d4rt_seen),
                                   ("d4rt, 3D output projected", project(xyz, k), d4rt_seen)]:
        error = np.linalg.norm((pixels - gt_uv) * [256 / width, 256 / height], axis=-1)
        for label, low, high in [("all", 1, shape[0]), *((f"{a}-{b}", a, b) for a, b in RANGES)]:
            mask = visible & (gap >= low) & (gap <= high)
            if mask.any():
                errors.append({"sequence": name, "tracker": tracker,
                               "frames_from_query": label,
                               "median_error_px": np.nanmedian(error[mask]),
                               "missed": (~shown[mask]).mean()})
    return rows, errors


def focal_lengths(sample, args):
    """Focal lengths implied by D4RT (formula of its paper, median over points), VGGT's and the true ones."""
    k, visible = np.asarray(sample["intrinsics"], float), sample["gt_visible"]
    height, width = sample["video"].shape[1:3]
    xyz, uv, seen = load_d4rt(args.d4rt_cache, visible.shape)
    points, uv = xyz[visible & seen], uv[visible & seen]
    with np.load(Path(args.depth_cache) / f"{sample['name']}.npz") as cache:
        vggt = np.median(cache["intrinsics"], axis=0)
    # f = Z (u - 0.5) / X, with the principal point at the image centre; near-zero X is unstable.
    d4rt = []
    for axis, size in enumerate((width, height)):
        offset, ratio = uv[:, axis] - 0.5, points[:, axis] / points[:, 2]
        keep = np.abs(offset) > 0.05
        d4rt.append(np.median(offset[keep] / ratio[keep]) * size)
    return [{"sequence": sample["name"], "source": source, "fx": fx, "fy": fy,
             "fx_error": fx / k[0] - 1, "fy_error": fy / k[1] - 1}
            for source, (fx, fy) in [("dataset", k[:2]), ("vggt", vggt[:2]), ("d4rt", d4rt)]]


def behaviour(sample, folder):
    """3D errors of the seven Q9 methods, after the official median scaling."""
    gt, visible = sample["gt_tracks"], sample["gt_visible"]
    after_query = np.arange(len(gt))[:, None] != sample["queries"][:, 0][None]
    rows = []
    for name in Q9_METHODS:
        with np.load(Path(folder) / name / f"{sample['name']}_predictions.npz") as saved:
            points, shown = saved["tracks"], saved["visible"].astype(bool)
        both = visible & shown
        points = points * (np.median(np.linalg.norm(gt[both], axis=-1))
                           / np.median(np.linalg.norm(points[both], axis=-1)))
        error = np.linalg.norm(points - gt, axis=-1)[visible & after_query] * 100
        step = np.linalg.norm(np.diff(points, axis=0), axis=-1)[shown[1:] & shown[:-1]] * 100
        rows.append({"tracker": name, "median_error_cm": np.median(error),
                     "p90_error_cm": np.percentile(error, 90),
                     "jumps_over_20cm": (step > 20).mean(),
                     "missed": (~shown[visible & after_query]).mean(),
                     "occluded_called_visible": shown[~visible].mean()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/tapvid3d")
    parser.add_argument("--table", default="results/3d/table.csv")
    parser.add_argument("--depth-cache", default="cache/depth/vggt")
    parser.add_argument("--vggt-checkpoints", default="results/checkpoints/vggt_3d")
    parser.add_argument("--d4rt-cache", default="cache/d4rt_tracks")
    parser.add_argument("--q9", default="results/3d/q9/juggle_5")
    parser.add_argument("--output-dir", type=Path, default=Path("results/3d"))
    args = parser.parse_args()

    table = pd.read_csv(args.table).set_index(["tracker", "sequence"])
    rows, errors, focals, q9 = [], [], [], []
    for sample in load_tapvid3d(args.data, SUBSET):
        new_rows, new_errors = breakdown(sample, args, table)
        rows += new_rows
        errors += new_errors
        focals += focal_lengths(sample, args)
        if sample["name"] == "juggle_5":
            q9 = behaviour(sample, args.q9)

    for name, content in [("q10_breakdown", rows), ("q10_2d_errors", errors),
                          ("q10_focal_lengths", focals), ("q9_behaviour", q9)]:
        frame = pd.DataFrame(content)
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{frame.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
