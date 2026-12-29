import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.tracking.vggt_3d import VGGT3DTracker


class SyntheticTracker(VGGT3DTracker):
    def __init__(
        self, checkpoint_dir, model_id="synthetic-v1",
        interrupt_after_save=False, visibility_threshold=0.5,
    ):
        super().__init__(
            checkpoint_dir=checkpoint_dir,
            window=8,
            overlap=2,
            visibility_threshold=visibility_threshold,
            model=object(),
        )
        self.model_id = model_id
        self.interrupt_after_save = interrupt_after_save
        self.computed_groups = []

    def _load_model(self):
        pass

    def _model_fingerprint(self):
        return {"synthetic_model": self.model_id}

    def _resize_video(self, video, resized_size):
        return video

    def _track_path(self, resized_video, direction, query_time, *args):
        if direction > 0:
            self.computed_groups.append(query_time)
        return super()._track_path(
            resized_video, direction, query_time, *args
        )

    def _track_window(
        self, resized_video, frame_indices, points,
        original_size, resized_size,
    ):
        coordinates = np.repeat(
            np.asarray(points, dtype=np.float32)[None],
            len(frame_indices),
            axis=0,
        )
        offsets = np.asarray(frame_indices) - frame_indices[0]
        coordinates += offsets[:, None, None]
        visible = np.ones(coordinates.shape[:2], dtype=bool)
        return coordinates, visible

    def _save_group_checkpoint(self, *args, **kwargs):
        super()._save_group_checkpoint(*args, **kwargs)
        if self.interrupt_after_save:
            self.interrupt_after_save = False
            raise KeyboardInterrupt


class VGGTCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.video = np.zeros((6, 14, 14, 3), dtype=np.uint8)
        self.queries = np.asarray(
            [[0, 1, 1], [2, 2, 1], [4, 1, 2]], dtype=np.float64
        )

    def test_interruption_resume_and_compatibility(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_dir = Path(temporary) / "resume"
            interrupted = SyntheticTracker(
                checkpoint_dir, interrupt_after_save=True
            )
            with self.assertRaises(KeyboardInterrupt):
                interrupted._track_2d(
                    self.video, self.queries, sample_name="juggle_5"
                )
            self.assertEqual(interrupted.computed_groups, [0])

            resumed = SyntheticTracker(checkpoint_dir)
            resumed_tracks, resumed_visible = resumed._track_2d(
                self.video, self.queries, sample_name="juggle_5"
            )
            self.assertEqual(resumed.computed_groups, [2, 4])

            uninterrupted = SyntheticTracker(Path(temporary) / "baseline")
            baseline_tracks, baseline_visible = uninterrupted._track_2d(
                self.video, self.queries, sample_name="juggle_5"
            )
            np.testing.assert_allclose(
                resumed_tracks, baseline_tracks, equal_nan=True
            )
            np.testing.assert_array_equal(resumed_visible, baseline_visible)

            incompatible_trackers = (
                SyntheticTracker(checkpoint_dir, model_id="synthetic-v2"),
                SyntheticTracker(checkpoint_dir, visibility_threshold=0.6),
            )
            changed_video = self.video.copy()
            changed_video[0, 0, 0, 0] = 1
            changed_queries = self.queries.copy()
            changed_queries[0, 1] += 1
            for tracker, video in (
                (incompatible_trackers[0], self.video),
                (incompatible_trackers[1], self.video),
            ):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    tracker._track_2d(
                        video, self.queries, sample_name="juggle_5"
                    )

            for video, queries, geometry_hash in (
                (changed_video, self.queries, None),
                (self.video, changed_queries, None),
                (self.video, self.queries, "changed-geometry"),
            ):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    resumed._track_2d(
                        video,
                        queries,
                        sample_name="juggle_5",
                        geometry_hash=geometry_hash,
                    )

    def test_model_uses_memory_efficient_local_checkpoint_loader(self):
        class FakeVGGT:
            pass

        model = SimpleNamespace(
            camera_head=object(),
            depth_head=object(),
            point_head=object(),
            track_head=object(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.pt"
            checkpoint.touch()
            tracker = VGGT3DTracker(
                device="cpu",
                checkpoint=checkpoint,
                vggt_root=Path(temporary),
            )
            with patch(
                "src.tracking.vggt_3d.load_vggt_module",
                return_value=SimpleNamespace(VGGT=FakeVGGT),
            ) as load_module:
                with patch(
                    "src.tracking.vggt_3d.load_memory_efficient",
                    return_value=model,
                ) as load_model:
                    tracker._load_model()

        load_module.assert_called_once_with(Path(temporary))
        load_model.assert_called_once_with(
            FakeVGGT, checkpoint.absolute(), "cpu"
        )
        self.assertIs(tracker.model, model)
        self.assertIsNone(model.camera_head)
        self.assertIsNone(model.depth_head)
        self.assertIsNone(model.point_head)
        self.assertIsNotNone(model.track_head)

    def test_missing_checkpoint_fails_without_loading_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "missing.pt"
            tracker = VGGT3DTracker(
                device="cpu",
                checkpoint=checkpoint,
                vggt_root=Path(temporary),
            )
            with patch("src.tracking.vggt_3d.load_vggt_module") as load_module:
                with self.assertRaisesRegex(FileNotFoundError, "VGGT weights missing"):
                    tracker._load_model()

        load_module.assert_not_called()


if __name__ == "__main__":
    unittest.main()
