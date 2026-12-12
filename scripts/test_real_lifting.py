"""Exact lifting test on real TAPVid-3D sequences, for every trajectory.

GT 3D points are projected to 2D with the GT intrinsics, then lifted back
with `lift_tracks` using a depth map that holds the GT depth of the point.
Every point and every valid frame must be recovered exactly, and the
reassembled sequence must score 3D-AJ = APD_3D = OA = 1.0.

Usage:
    python -m scripts.test_real_lifting [--data data/tapvid3d]
        [--subset configs/subsets/tapvid3d_test.txt]
"""
import argparse
import numpy as np

from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import lift_tracks
from src.evaluation.metrics import evaluate_3d


parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/tapvid3d")
parser.add_argument("--subset", default="configs/subsets/tapvid3d_test.txt")
args = parser.parse_args()

n_sequences = 0

for sample in load_tapvid3d(args.data, args.subset):

    gt = sample["gt_tracks"]
    visible = sample["gt_visible"]
    k = sample["intrinsics"]

    _, h, w, _ = sample["video"].shape

    with np.errstate(divide="ignore", invalid="ignore"):
        uv = gt[..., :2] / gt[..., 2:3]
        uv = uv * k[:2] + k[2:]

    valid = (
        visible
        & np.isfinite(gt).all(axis=-1)
        & np.isfinite(uv).all(axis=-1)
        & (gt[..., 2] > 0)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] <= w - 1)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] <= h - 1)
    )

    pred = np.zeros_like(gt, dtype=np.float64)
    n_points = 0

    # One point at a time: the depth map is constant and equal to the
    # GT depth of that point, so bilinear sampling returns it exactly.
    for point_id in range(gt.shape[1]):

        frames = np.flatnonzero(valid[:, point_id])

        if len(frames) == 0:
            continue

        xyz = gt[frames, point_id][:, None, :]
        tracks_2d = uv[frames, point_id][:, None, :]
        t = len(frames)

        depth = np.broadcast_to(
            xyz[:, 0, 2][:, None, None], (t, h, w)
        )

        lifted = lift_tracks(
            tracks_2d,
            np.ones((t, 1), dtype=bool),
            depth,
            np.tile(k, (t, 1)),
        )

        np.testing.assert_allclose(lifted, xyz, rtol=1e-5, atol=1e-5)

        pred[frames, point_id] = lifted[:, 0]
        n_points += 1

    # Score the reassembled sequence. Frames that are not valid are
    # marked occluded in both GT and prediction.
    test_sample = dict(sample, gt_tracks=np.where(valid[..., None], gt, 0),
                       gt_visible=valid)

    scores = evaluate_3d(test_sample, pred, valid)

    print(sample["name"], f"{n_points} points", scores)

    for key, value in scores.items():
        assert np.isclose(value, 1.0), (sample["name"], key, value)

    n_sequences += 1

if n_sequences == 0:
    raise ValueError(f"No sequences found in {args.data}")

print(f"All real lifting tests passed ({n_sequences} sequences).")
