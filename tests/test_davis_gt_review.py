"""GT reviewer contracts; image/coordinate checks use a real frozen DAVIS clip if available."""
import base64
import io
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from scripts.review_davis_gt import ROOT, render_html, require_ignored
from src.datasets.selection import load_selection


class ReviewTests(unittest.TestCase):
    def reference_clip(self):
        path = ROOT / 'data/selections/my_selection/clip_030.npz'
        if not path.is_file():
            self.skipTest('Needs frozen real car-shadow selection')
        return load_selection(path)

    def test_artifacts_must_be_ignored(self):
        path = ROOT / 'results/gt-review/test-preview.html'
        self.assertEqual(require_ignored(path), path)
        with self.assertRaises(ValueError):
            require_ignored(ROOT / 'docs/test-preview.html')

    def test_real_clip_payload_preserves_visible_points_and_rgb(self):
        clip = self.reference_clip()
        self.assertEqual(clip['window_id'], 'car-shadow:0-19:s1')
        page = render_html(clip)
        payload = json.loads(page.split('const d=', 1)[1].split(';\nconst el=', 1)[0])
        self.assertEqual(payload['frames'], clip['frame_indices'].tolist())
        self.assertEqual(payload['pointIds'], clip['point_ids'].tolist())
        self.assertEqual(payload['queryFrames'], clip['frame_indices'][clip['queries'][:, 0].astype(int)].tolist())
        for t in (0, 9, 19):
            frame = Image.open(io.BytesIO(base64.b64decode(payload['images'][t].split(',', 1)[1])))
            np.testing.assert_array_equal(np.asarray(frame), clip['video'][t])
        hidden = 0
        for t, row in enumerate(payload['xy']):
            for i, pos in enumerate(row):
                if clip['gt_visible'][t, i]:
                    np.testing.assert_array_equal(pos, clip['gt_tracks'][t, i])
                else:
                    hidden += 1
                    self.assertIsNone(pos)
        self.assertGreater(hidden, 0)
        self.assertEqual(set(payload), {'sequence','clipId','frames','pointIds','queryFrames','hw',
                                       'queryMode','xy','storageKey','images'})

    def test_known_camera_pan_and_motion_groups(self):
        from src.datasets.davis_motion import suggest_motion
        clip = self.reference_clip()
        report = suggest_motion(clip)
        self.assertEqual(report['camera'], 'moving')
        found = {row['point_id']: row for row in report['points']}
        self.assertEqual(set(found), set(clip['point_ids']))
        # Reviewed points are used to check the output, not to fit the transforms.
        self.assertGreaterEqual(sum(found[i]['candidate'] == 'moving' for i in range(5)), 3)
        self.assertGreaterEqual(sum(found[i]['candidate'] == 'fixed' for i in range(10, 25)), 8)
        for col, pt in enumerate(clip['point_ids']):
            for pair in found[pt]['evidence']:
                self.assertTrue(clip['gt_visible'][pair['a'], col] and clip['gt_visible'][pair['b'], col])
