"""Contract tests only: no DAVIS data, checkpoint, torch or GPU required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.tracking.vggt import DEFAULT_THRESHOLD, DEFAULT_VISIBILITY_RULE, VGGTTracker2D, visibility_mask


class VisibilityTests(unittest.TestCase):
    def test_strict_finite_cutoffs(self):
        vis = np.array([.5, .6, .6, .6, np.inf, np.nan, .8])
        conf = np.array([1., .7, np.nan, .9, 1., 1., np.inf])
        np.testing.assert_array_equal(visibility_mask(vis, conf, 'vis', 0.5),
                                      [False, True, True, True, False, False, True])
        np.testing.assert_array_equal(visibility_mask(vis, conf, 'vis_times_conf', 0.5),
                                      [False, False, False, True, False, False, False])
        with self.assertRaises(ValueError):
            VGGTTracker2D(visibility_rule='unknown')

    def test_frozen_defaults_and_explicit_legacy_override(self):
        import argparse
        from scripts.pilot_2d import add_vggt_options

        parser = argparse.ArgumentParser()
        add_vggt_options(parser)
        default = parser.parse_args([])
        self.assertEqual((default.vggt_window_size, default.vggt_visibility_rule,
                          default.vggt_visibility_threshold), (20, 'vis_times_conf', 0.1))
        self.assertEqual((DEFAULT_VISIBILITY_RULE, DEFAULT_THRESHOLD), ('vis_times_conf', 0.1))
        legacy = parser.parse_args(['--vggt-window-size', 'full', '--vggt-visibility-rule', 'vis',
                                    '--vggt-visibility-threshold', '0.5'])
        self.assertEqual((legacy.vggt_window_size, legacy.vggt_visibility_rule,
                          legacy.vggt_visibility_threshold), (None, 'vis', 0.5))

    def test_each_query_group_runs_once_for_both_rules(self):
        tracker = object.__new__(VGGTTracker2D)
        tracker._preprocess = None
        tracker.window_size = 20
        video = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        queries = np.array([[1., 2., 2.], [3., 1., 1.], [0., 3., 3.]])
        transform = dict(source_hw=(8, 8), resized_hw=(8, 8), input_hw=(8, 8), crop_top=0)

        def fake_infer(images, xy):
            pos = np.broadcast_to(xy, (len(images), *xy.shape))
            return pos, np.ones(pos.shape[:2]), np.zeros(pos.shape[:2])

        with patch('src.tracking.vggt.preprocess_frames', return_value=(video, transform)), \
             patch.object(tracker, '_infer', side_effect=fake_infer) as infer:
            pos, masks = tracker.track_visibility_candidates(video, queries)
            self.assertEqual(infer.call_count, 2)  # last-frame query has no scored targets
            for rule, mask in masks.items():
                tracker.visibility_rule = rule
                xy, visible = tracker.track(video, queries)
                np.testing.assert_array_equal(pos, xy)
                np.testing.assert_array_equal(mask, visible)
            self.assertTrue(masks['vis'][2, 0])
            self.assertFalse(masks['vis_times_conf'][2, 0])

    def test_tuner_scores_both_masks_from_one_worker_result(self):
        from scripts.tune import tune_vggt
        import json
        sample = dict(name='fixture', video=np.zeros((2, 4, 6, 3), np.uint8), queries=np.zeros((1, 3)),
                      gt_tracks=np.zeros((2, 1, 2)), gt_visible=np.ones((2, 1), bool))

        def fake_worker(command, check):
            self.assertTrue(check)
            path = Path(command[-1])
            with np.load(path) as inputs:
                self.assertEqual(set(inputs.files), {'video', 'queries'})
            out = Path(command[command.index('--output') + 1])
            (out / 'model.json').write_text(json.dumps(dict(window_size=20, bidirectional=False, checkpoint_sha256='fixture')))
            np.savez(out / path.name, tracks=np.zeros((2, 1, 2)), vis=np.full((2, 1), .7), conf=np.full((2, 1), .7))

        with tempfile.TemporaryDirectory() as tmp, patch('scripts.tune.subprocess.run', side_effect=fake_worker) as worker, \
             patch('scripts.tune.evaluate_2d', side_effect=lambda s, xy, mask: {'AJ': float(mask.mean())}) as score:
            cache = Path(tmp) / 'raw'
            rows = tune_vggt([sample], 'model-python', cache, thresholds=[.5])
            self.assertEqual([(r['visibility_rule'], r['AJ']) for r in rows], [('vis', 1.), ('vis_times_conf', 0.)])
            self.assertIs(score.call_args_list[0].args[1], score.call_args_list[1].args[1])
            rows = tune_vggt([sample], None, cache, reuse=True, thresholds=[.4])
            self.assertTrue(all(r['AJ'] == 1 for r in rows))
            with self.assertRaises(FileExistsError):
                tune_vggt([sample], None, cache)
            with self.assertRaises(ValueError):
                tune_vggt([sample], None, cache, reuse=True, window_size=8)
            worker.assert_called_once()

    def test_rescoring_supplies_rgb_and_preserves_point_selection(self):
        from src.evaluation.predictions import save_prediction, score_prediction
        clip = dict(video=np.zeros((2, 4, 6, 3), np.uint8), frame_indices=np.arange(2),
                    point_ids=np.array([9, 3]), queries=np.zeros((2, 3)), name='fixture',
                    gt_tracks=np.zeros((2, 2, 2)), gt_visible=np.ones((2, 2), bool), window_id='fixture')
        with tempfile.TemporaryDirectory() as tmp, patch('src.evaluation.metrics.evaluate_2d', return_value={'AJ': 1.}) as score:
            path = Path(tmp) / 'bundle.npz'
            save_prediction(path, clip, clip['gt_tracks'], clip['gt_visible'], {})
            score_prediction(path, video=clip['video'], point_ids=[3])
            sample, tracks, visible = score.call_args.args
            self.assertIs(sample['video'], clip['video'])
            self.assertEqual(tracks.shape, (2, 1, 2))
            self.assertEqual(visible.shape, (2, 1))
            with self.assertRaises(ValueError):
                score_prediction(path, video=clip['video'][:1])


if __name__ == '__main__':
    unittest.main()
