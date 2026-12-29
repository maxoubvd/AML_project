import unittest

import numpy as np

from src.tracking.d4rt_lora import D4RTDatasetIntrinsics3D

INTRINSICS = np.array([280.0, 300.0, 31.0, 23.0])


class _FakeRunner:
    """D4RT output with the right pixels and depth, but X and Y of another camera."""

    def __init__(self, points, visible, size):
        width, height = size
        fx, fy, cx, cy = INTRINSICS
        pixels = np.stack([points[..., 0] / points[..., 2] * fx + cx,
                           points[..., 1] / points[..., 2] * fy + cy], -1)
        wrong = points * [0.7, 0.7, 1.0]
        self.output = {"tracks_uv_norm": (pixels / [width - 1, height - 1]).transpose(1, 0, 2),
                       "tracks_xyz_local": wrong.transpose(1, 0, 2),
                       "tracks_visibility": visible.T}

    def run(self, video, queries):
        return self.output


class D4RTDatasetIntrinsicsTest(unittest.TestCase):
    def test_recovers_points_from_pixels_depth_and_dataset_camera(self):
        rng = np.random.default_rng(0)
        points = rng.uniform([-0.2, -0.1, 1.0], [0.2, 0.1, 4.0], size=(5, 3, 3))  # (T, N, 3)
        visible = rng.random((5, 3)) > 0.5
        tracker = D4RTDatasetIntrinsics3D.__new__(D4RTDatasetIntrinsics3D)
        tracker.runner = _FakeRunner(points, visible, size=(64, 48))

        tracks, predicted = tracker.track(np.zeros((5, 48, 64, 3), np.uint8), None, INTRINSICS)

        np.testing.assert_allclose(tracks, points, atol=1e-5)
        np.testing.assert_array_equal(predicted, visible)
        self.assertEqual(tracker.intrinsics_source, "dataset")


if __name__ == "__main__":
    unittest.main()
