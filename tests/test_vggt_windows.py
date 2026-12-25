"""VGGT model-boundary tests; integer frame labels, no weights or DAVIS data."""
import unittest
from unittest.mock import patch

import numpy as np

from src.tracking.vggt import VGGTTracker2D
from src.tracking.vggt_windows import DEFAULT_WINDOW_SIZE, parse_window_size


class WindowTests(unittest.TestCase):
    def test_multiblock_late_anchor_and_output_order(self):
        tracker = object.__new__(VGGTTracker2D)
        tracker.window_size, tracker._preprocess = 4, None
        frames = np.arange(11)
        # Two points share a late query. A last-frame query has no scored targets.
        queries = np.array([[2., 1., 2.], [10., 4., 5.], [2., 3., 4.]])
        xy = queries[[0, 2], 1:]
        transform = dict(source_hw=(8, 8), resized_hw=(8, 8), input_hw=(8, 8), crop_top=0)
        calls = []

        def model(ids, anchor_xy):
            calls.append(ids.tolist())
            np.testing.assert_array_equal(anchor_xy, xy)
            pos = ids[:, None, None] + anchor_xy[None, :, :]
            pos[0] += 100 * len(calls)  # detect any overwrite by a repeated anchor
            shape = pos.shape[:2]
            return pos, np.ones(shape), np.broadcast_to((ids % 2)[:, None], shape)

        with patch('src.tracking.vggt.preprocess_frames', return_value=(frames, transform)), \
             patch.object(tracker, '_infer', side_effect=model):
            pos, masks = tracker.track_visibility_candidates(frames, queries)
        self.assertEqual(calls, [[2, 3, 4, 5], [2, 6, 7, 8], [2, 9, 10]])
        np.testing.assert_array_equal(pos[2, [0, 2]], xy + 102)
        for t in range(3, 11):
            np.testing.assert_array_equal(pos[t, [0, 2]], xy + t)
            np.testing.assert_array_equal(masks['vis'][t, [0, 2]], [True, True])
            np.testing.assert_array_equal(masks['vis_times_conf'][t, [0, 2]], [bool(t % 2)] * 2)
        np.testing.assert_array_equal(pos[10, 1], queries[1, 1:])

    def test_backward_indices_anchor_raw_scores_and_last_query(self):
        tracker = object.__new__(VGGTTracker2D)
        tracker._preprocess, tracker.window_size, tracker.bidirectional = None, 3, True
        frames = np.arange(8)
        queries = np.array([[5., 4., 1.], [7., 2., 2.], [0., 1., 3.]])
        transform = dict(source_hw=(8, 8), resized_hw=(8, 8), input_hw=(8, 8), crop_top=0)
        calls = []

        def model(ids, xy):
            anchor = int(ids[0]); calls.append(ids.tolist())
            np.testing.assert_array_equal(xy, queries[queries[:, 0] == anchor, 1:])
            pos = ids[:, None, None] + xy[None]
            v = ids[:, None] / 10.; c = 1 - v
            if len(ids) > 1 and ids[1] < anchor:
                v[0] = .25  # must not overwrite an existing forward anchor
            return pos, v, c

        with patch('src.tracking.vggt.preprocess_frames', return_value=(frames, transform)), \
             patch.object(tracker, '_infer', side_effect=model):
            pos, v, c = tracker.track_raw(frames, queries)
        self.assertEqual([x for x in calls if x[0] == 5], [[5, 6, 7], [5, 4, 3], [5, 2, 1], [5, 0]])
        for col in range(3):
            np.testing.assert_array_equal(pos[:, col], frames[:, None] + queries[col, 1:])
            np.testing.assert_allclose(c[:, col], 1 - frames / 10.)
            expected = frames / 10.
            if col == 1: expected[-1] = .25  # last-frame query has only a backward pass
            np.testing.assert_allclose(v[:, col], expected)

    def test_full_or_fitting_suffix_passed_unchanged(self):
        tracker = object.__new__(VGGTTracker2D)
        for size, n in [(None, 39), (DEFAULT_WINDOW_SIZE, 20), (4, 3)]:
            tracker.window_size = size
            images, xy = np.arange(n), np.zeros((2, 2))
            with patch.object(tracker, '_infer', return_value=('positions', 'vis', 'conf')) as infer:
                self.assertEqual(tracker._infer_suffix(images, xy), ('positions', 'vis', 'conf'))
                infer.assert_called_once_with(images, xy)

    def test_pairwise_mode_and_validation(self):
        tracker = object.__new__(VGGTTracker2D)
        tracker.window_size = parse_window_size('2')
        with patch.object(tracker, '_infer', side_effect=lambda ids, xy: (ids, ids, ids)) as infer:
            outputs = tracker._infer_suffix(np.arange(4), np.zeros((1, 2)))
            self.assertEqual([c.args[0].tolist() for c in infer.call_args_list], [[0, 1], [0, 2], [0, 3]])
            for arr in outputs:
                np.testing.assert_array_equal(arr, np.arange(4))
        self.assertIsNone(parse_window_size('full'))
        for size in (0, 1, -3, True, 2.5):
            with self.assertRaises(ValueError):
                VGGTTracker2D(window_size=size)
