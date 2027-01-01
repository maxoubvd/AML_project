"""Relay contract checks with a stub only at the model inference boundary."""
import unittest
from unittest.mock import patch

import numpy as np

from src.tracking.vggt import visibility_mask
from src.tracking.vggt_chained import ChainedVGGTTracker2D


class ChainedTests(unittest.TestCase):
    def test_exact_relay_frames_occlusion_and_invalid_anchors(self):
        tracker = object.__new__(ChainedVGGTTracker2D)
        tracker.window_size = 3
        frames = np.broadcast_to(np.arange(6)[:, None, None, None], (6, 3, 8, 16))
        queries = np.array([[1., 2.], [4., 2.], [6., 2.]])
        calls = []

        def model(images, anchors):
            ids = images[:, 0, 0, 0].tolist()
            calls.append((ids, anchors.copy()))
            pos = np.broadcast_to(anchors, (len(ids), *anchors.shape)).copy()
            pos[:, :, 0] += np.arange(len(ids))[:, None]
            v = np.ones(pos.shape[:2])
            if ids[0] == 0:
                pos[-1, 1, 0] = 16  # exactly at the exclusive crop edge
                pos[-1, 2, 0] = np.nan
                v[-1, 0] = 0.  # should still relay a valid coordinate
            else:
                pos[0] = 99.  # repeated anchor output must not overwrite previous target
            return pos, v, np.ones_like(v)

        with patch.object(tracker, '_infer', side_effect=model):
            pos, v, c = tracker._infer_suffix(frames, queries)
        self.assertEqual([x[0] for x in calls], [[0, 1, 2], [2, 3, 4], [4, 5]])
        np.testing.assert_array_equal(calls[0][1], queries)
        np.testing.assert_array_equal(calls[1][1], [[3., 2.]])
        np.testing.assert_array_equal(calls[2][1], [[5., 2.]])
        np.testing.assert_array_equal(pos[:, 0, 0], np.arange(1, 7))
        np.testing.assert_array_equal(pos[3:, 1:, 0], np.full((3, 2), -16.))
        self.assertTrue(np.isfinite(pos).all())
        self.assertTrue(np.isnan(v[3:, 1:]).all() and np.isnan(c[3:, 1:]).all())
        visible = visibility_mask(v, c, 'vis_times_conf', .1)
        self.assertFalse(visible[2, 0])
        self.assertTrue(visible[3, 0])
        self.assertFalse(visible[3:, 1:].any())

    def test_fitting_suffix_passes_images_and_original_coordinates_unchanged(self):
        tracker = object.__new__(ChainedVGGTTracker2D)
        tracker.window_size = 3
        frames, queries = np.empty((3, 3, 8, 16)), np.zeros((2, 2))
        with patch.object(tracker, '_infer', return_value=object()) as model:
            self.assertIs(tracker._infer_suffix(frames, queries), model.return_value)
        model.assert_called_once_with(frames, queries)
