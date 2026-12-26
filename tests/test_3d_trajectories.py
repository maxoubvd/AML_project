import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.make_3d_trajectories import (
    DEFAULT_TRACKERS,
    TRACKER_CHOICES,
    _official_median_scale,
    _plot_trajectories,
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
    def test_default_plot_has_seven_methods_with_shared_coordinates(self):
        self.assertEqual(len(DEFAULT_TRACKERS), 7)
        self.assertEqual(DEFAULT_TRACKERS, TRACKER_CHOICES)

        gt_tracks = np.asarray(
            [
                [[0, 0, 1], [1, 0, 2], [-1, 0, 1]],
                [[1, 0, 1], [2, 1, 2], [-0.5, 0, 1.5]],
                [[2, 1, 1], [3, 1, 3], [0, 1, 2]],
                [[3, 1, 2], [4, 2, 3], [1, 2, 2]],
            ],
            dtype=np.float32,
        )
        sample = {
            "name": "synthetic",
            "gt_tracks": gt_tracks,
            "gt_visible": np.ones(gt_tracks.shape[:2], dtype=bool),
            "queries": np.asarray(
                [[0, 10, 10], [1, 11, 11], [2, 12, 12]], dtype=np.float64
            ),
        }
        cam_to_world = np.repeat(
            np.eye(4, dtype=np.float32)[None], len(gt_tracks), axis=0
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prediction_dir = root / "predictions"
            for index, tracker in enumerate(DEFAULT_TRACKERS):
                method_tracks = gt_tracks + np.asarray(
                    [0.1 * index, 0, 0], dtype=np.float32
                )
                tracker_dir = prediction_dir / tracker
                tracker_dir.mkdir(parents=True)
                np.savez(
                    tracker_dir / "synthetic_predictions.npz",
                    tracks=method_tracks,
                    visible=np.ones(gt_tracks.shape[:2], dtype=bool),
                    cam_to_world=cam_to_world,
                )

            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt

            closed_figures = []
            close_figure = plt.close

            def capture_figure(figure):
                closed_figures.append(figure)
                close_figure(figure)

            with patch("matplotlib.pyplot.close", side_effect=capture_figure):
                _plot_trajectories(
                    sample,
                    cam_to_world,
                    DEFAULT_TRACKERS,
                    prediction_dir,
                    root / "q9.png",
                    root / "selection.json",
                    num_trajectories=2,
                )

            figure = closed_figures[0]
            axes = [axis for axis in figure.axes if axis.get_visible()]
            self.assertEqual(len(axes), 7)
            self.assertTrue((root / "q9.png").is_file())
            selection = json.loads((root / "selection.json").read_text())
            self.assertEqual(selection["methods"], list(DEFAULT_TRACKERS))

            expected_query_points = gt_tracks[[0, 2], [0, 2]]
            reference_gt = [
                line
                for line in axes[0].lines
                if line.get_linestyle() == "--"
            ]
            self.assertEqual(len(reference_gt), 2)
            for axis in axes:
                np.testing.assert_allclose(axis.get_xlim3d(), axes[0].get_xlim3d())
                np.testing.assert_allclose(axis.get_ylim3d(), axes[0].get_ylim3d())
                np.testing.assert_allclose(axis.get_zlim3d(), axes[0].get_zlim3d())
                gt_lines = [
                    line for line in axis.lines if line.get_linestyle() == "--"
                ]
                self.assertEqual(len(gt_lines), 2)
                for line, reference in zip(gt_lines, reference_gt):
                    for values, expected in zip(
                        line.get_data_3d(), reference.get_data_3d()
                    ):
                        np.testing.assert_allclose(values, expected)
                query_collection = next(
                    collection
                    for collection in axis.collections
                    if collection.get_label() == "Official query anchors"
                )
                np.testing.assert_allclose(
                    np.column_stack(query_collection._offsets3d),
                    expected_query_points,
                )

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
