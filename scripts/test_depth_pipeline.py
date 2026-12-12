import numpy as np
from tempfile import TemporaryDirectory

from src.models.depth.cache import estimate_cached
from src.tracking.gt_depth_lifting import GT2DDepthLifting
from src.evaluation.metrics import evaluate_3d


class DummyDepth:
    name = "test"
    calls = 0

    def estimate(self, video):
        self.calls += 1
        t, h, w, _ = video.shape

        return {
            "depth": np.full((t, h, w), 2.0),
            "intrinsics": np.tile([50, 50, 32, 32], (t, 1)),
            "cam_to_world": np.tile(np.eye(4), (t, 1, 1))
        }


video = np.zeros((5, 64, 64, 3), dtype=np.uint8)
gt = np.tile([[0., 0., 2.], [0.2, 0.4, 2.]], (5, 1, 1))

sample = {
    "name": "test_sequence",
    "video": video,
    "gt_tracks": gt,
    "gt_visible": np.ones((5, 2), dtype=bool),
    "intrinsics": np.array([50., 50., 32., 32.]),
    "queries": np.array([[0., 32., 32.], [0., 37., 42.]])
}

model = DummyDepth()

with TemporaryDirectory() as cache:
    estimate_cached(model, video, sample["name"], cache)
    estimate_cached(model, video, sample["name"], cache)

    assert model.calls == 1
    print("Cache test passed.")

    tracks, visible = GT2DDepthLifting(
        model.name, cache_dir=cache
    ).track_sample(sample)

    scores = evaluate_3d(sample, tracks, visible)

    print(scores)
    assert np.isclose(scores["3D-AJ"], 1.0)

    print("Depth pipeline test passed.")