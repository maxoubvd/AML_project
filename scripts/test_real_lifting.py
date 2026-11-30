import numpy as np

from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import lift_tracks
from src.evaluation.metrics import evaluate_3d


data_path = "../AML_project/Open-d4rt/data/worldtrack_release"
subset = "configs/subsets/tapvid3d_test.txt"

for sample in load_tapvid3d(data_path, subset):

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

    point_ids = np.argsort(valid.sum(axis=0))[-3:]

    for point_id in point_ids:

        frames = np.flatnonzero(valid[:, point_id])

        if len(frames) < 2:
            raise ValueError("Not enough valid frames")

        xyz = gt[frames, point_id][:, None, :]
        tracks_2d = uv[frames, point_id][:, None, :]

        t = len(frames)

        depth = np.broadcast_to(
            xyz[:, 0, 2][:, None, None],
            (t, h, w)
        )

        vis = np.ones((t, 1), dtype=bool)
        intrinsics = np.tile(k, (t, 1))

        pred = lift_tracks(
            tracks_2d, vis, depth, intrinsics
        )

        np.testing.assert_allclose(
            pred, xyz, rtol=1e-5, atol=1e-5
        )

        test_sample = {
            "video": sample["video"][frames],
            "gt_tracks": xyz,
            "gt_visible": vis,
            "intrinsics": k,
            "queries": np.column_stack(
                (np.zeros(1), tracks_2d[0])
            )
        }

        scores = evaluate_3d(test_sample, pred, vis)

        print(sample["name"], "Point:", point_id)
        print("Valid frames:", t)
        print(scores)

        assert np.isclose(scores["3D-AJ"], 1.0)

print("All real lifting tests passed.")