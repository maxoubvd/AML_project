import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.make_3d_trajectories import (
    _metadata,
    _read_reusable_prediction,
    _save_prediction,
)


class Q9CacheFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "tiny_predictions.npz"
        self.sample = {
            "name": "tiny",
            "video": np.zeros((1, 1, 1, 3), dtype=np.uint8),
            "queries": np.zeros((1, 3), dtype=np.float64),
            "gt_tracks": np.array([[[0, 0, 1]]], dtype=np.float32),
            "gt_visible": np.ones((1, 1), dtype=bool),
            "intrinsics": np.array([1, 1, 0, 0], dtype=np.float32),
        }
        self.cam_to_world = np.eye(4, dtype=np.float32)[None]

    def _save_with_metadata(self, tracker, metadata):
        _save_prediction(
            self.path,
            tracker,
            self.sample["gt_tracks"],
            self.sample["gt_visible"],
            self.sample,
            self.cam_to_world,
            metadata,
        )

    def test_legacy_dataset_lifted_predictions_are_not_reused(self):
        metadata = _metadata("tiny", "lk_depth", "sample", "geometry")
        del metadata["lifting_intrinsics_source"]
        self._save_with_metadata("lk_depth", metadata)

        expected = _metadata("tiny", "lk_depth", "sample", "geometry")
        self.assertIsNone(
            _read_reusable_prediction(
                self.path, expected, self.sample, self.cam_to_world
            )
        )

    def test_unaffected_d4rt_predictions_remain_reusable(self):
        metadata = _metadata("tiny", "d4rt", "sample", "geometry")
        self._save_with_metadata("d4rt", metadata)

        self.assertIsNotNone(
            _read_reusable_prediction(
                self.path, metadata, self.sample, self.cam_to_world
            )
        )


if __name__ == "__main__":
    unittest.main()
