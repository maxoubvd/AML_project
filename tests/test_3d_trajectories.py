import unittest
from unittest.mock import patch

import numpy as np

from scripts.make_3d_trajectories import (
    _official_median_scale,
    _select_trajectory_indices,
)
from src.tracking.cotracker import CoTracker3


class _FakeModel:
    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class TrajectoryScriptTests(unittest.TestCase):
    def test_median_scale_matches_official_shared_visibility_rule(self):
        gt_tracks = np.array(
            [[[2, 0, 0]], [[8, 0, 0]], [[4, 0, 0]]],
            dtype=np.float32,
        )
        pred_tracks = np.array(
            [[[1, 0, 0]], [[1, 0, 0]], [[2, 0, 0]]],
            dtype=np.float32,
        )
        gt_visible = np.ones((3, 1), dtype=bool)
        pred_visible = np.array([[True], [False], [True]])

        scale = _official_median_scale(
            gt_tracks, gt_visible, pred_tracks, pred_visible
        )

        self.assertAlmostEqual(scale, 2.0)

    def test_trajectory_selection_is_stable_and_uses_only_valid_ground_truth(self):
        tracks = np.zeros((4, 6, 3), dtype=np.float32)
        visible = np.zeros((4, 6), dtype=bool)
        visible[:1, 2] = True
        visible[:2, 3] = True
        visible[:3, 4] = True
        visible[:, 5] = True
        tracks[:, 5] = np.nan

        first = _select_trajectory_indices(tracks, visible, 2)
        second = _select_trajectory_indices(tracks, visible, 2)

        np.testing.assert_array_equal(first, [3, 4])
        np.testing.assert_array_equal(second, first)

    @patch("torch.hub.load")
    def test_cotracker_can_be_explicitly_placed_on_cpu(self, load_model):
        model = _FakeModel()
        load_model.return_value = model

        tracker = CoTracker3(device="cpu")

        self.assertEqual(tracker.device, "cpu")
        self.assertEqual(model.device, "cpu")
        load_model.assert_called_once_with(
            "facebookresearch/co-tracker", "cotracker3_offline", trust_repo=True
        )
