import numpy as np

from src.tracking.lifting import (
    lift_tracks,
    camera_to_world,
    world_to_camera
)
from src.evaluation.metrics import evaluate_3d


t, h, w = 5, 64, 64

k = np.array([50., 50., 32., 32.])
intrinsics = np.tile(k, (t, 1))

gt = np.tile(
    [[0., 0., 2.], [0.2, 0.4, 2.]],
    (t, 1, 1)
)

visible = np.ones((t, 2), dtype=bool)
depth = np.full((t, h, w), 2.)

tracks_2d = gt[..., :2] / gt[..., 2:3]
tracks_2d = tracks_2d * k[:2] + k[2:]

pred = lift_tracks(
    tracks_2d, visible, depth, intrinsics
)

np.testing.assert_allclose(pred, gt, atol=1e-6)

sample = {
    "video": np.zeros((t, h, w, 3), dtype=np.uint8),
    "gt_tracks": gt,
    "gt_visible": visible,
    "intrinsics": k,
    "queries": np.column_stack(
        (np.zeros(2), tracks_2d[0])
    )
}

metrics = evaluate_3d(sample, pred, visible)
print(metrics)

assert np.isclose(metrics["3D-AJ"], 1.0)

poses = np.tile(np.eye(4), (t, 1, 1))
poses[:, :3, 3] = [1, 2, 3]

world = camera_to_world(pred, poses)
camera = world_to_camera(world, poses)

np.testing.assert_allclose(camera, pred, atol=1e-6)

print("All lifting tests passed.")