"""Contract checks for the shared DAVIS manifest and cached predictions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.datasets.selection import load_selection
from src.datasets.tapvid import _read_windows
from src.evaluation.predictions import load_2d_for_sample

ROOT = Path(__file__).resolve().parents[1]


class DavisManifestTests(unittest.TestCase):
    def test_proposed_protocol_has_exact_tuning_and_held_out_cover(self):
        path = ROOT / 'configs/windows/davis_full_video_frame0_proposal.json'
        clips, mode = _read_windows(path)
        manifest = json.loads(path.read_text())
        self.assertEqual(len(clips), 30)
        self.assertEqual(mode, 'first-frame')
        for split, subset in [('tuning', 'davis_tuning'), ('held-out', 'davis_no_tuning')]:
            names = {r['sequence'] for r in manifest['clips'] if r['split'] == split}
            self.assertEqual(names, set((ROOT / f'configs/subsets/{subset}.txt').read_text().split()))
        self.assertEqual(clips['judo'], [(0, 34, 1)])

    def test_legacy_and_duplicate_clip_handling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'windows.json'
            path.write_text(json.dumps(dict(length=20, stride=1, starts={'judo': [0, 14]})))
            self.assertEqual(_read_windows(path), ({'judo': [(0, 20, 1), (14, 20, 1)]}, None))
            clip = dict(sequence='judo', start=0, length=34, stride=1)
            path.write_text(json.dumps(dict(schema_version=1, dataset='tapvid_davis', frame_index_base=0,
                                            query_mode='first-frame', clips=[clip, clip])))
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                _read_windows(path)

    def test_saved_predictions_reject_a_changed_query(self):
        frozen = ROOT / 'data/selections/davis-frame0-control/car-shadow.npz'
        cached = ROOT / 'results/vggt-davis-anchored-wGsxBx/car-shadow/anchored_w20/predictions.npz'
        if not (frozen.is_file() and cached.is_file()):
            self.skipTest('Needs real car-shadow RGB selection and saved stock VGGT run')
        clip = load_selection(frozen)
        index = {clip['window_id']: cached}
        tracks, visible = load_2d_for_sample(clip, index)
        self.assertEqual(tracks.shape, clip['gt_tracks'].shape)
        self.assertEqual(visible.dtype, np.bool_)
        wrong = clip['queries'].copy()
        wrong[0, 1] += 1
        with self.assertRaisesRegex(ValueError, 'does not match'):
            load_2d_for_sample(dict(clip, queries=wrong), index)
