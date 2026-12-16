import numpy as np
import torch

from src.tracking.dino_cv_3d import DinoConstantVelocity3DTracker
from src.tracking.lifted import Lifted3D


class _DepthEstimator:
    name = "vggt"

    def __init__(self, poses=None):
        self.estimate_count = 0
        self.poses = poses

    def estimate(self, video):
        self.estimate_count += 1
        frame_count, height, width = video.shape[:3]
        poses = self.poses
        if poses is None:
            poses = np.tile(np.eye(4), (frame_count, 1, 1))
        return {
            "depth": np.full((frame_count, height, width), 2, np.float32),
            "intrinsics": np.tile([2, 2, 0, 0], (frame_count, 1)).astype(np.float32),
            "cam_to_world": poses,
        }


class _ForwardTracker:
    name = "synthetic_2d"

    def track(self, video, queries):
        frame_count = len(video)
        tracks = np.tile(queries[None, :, 1:], (frame_count, 1, 1)).astype(np.float32)
        visible = np.zeros((frame_count, len(queries)), dtype=bool)
        visible[queries[:, 0].astype(int), np.arange(len(queries))] = True
        for index, query in enumerate(queries):
            visible[int(query[0]) :, index] = True
        return tracks, visible


class _FeatureMap:
    def __init__(self):
        self.feats = torch.zeros((2, 1, 1, 2))
        self.centers = []

    def sample(self, frame, xy):
        return torch.ones((len(xy), 2), dtype=torch.float32)

    def similarity(self, frame, descriptors):
        return torch.full((len(descriptors), 1, 1), 0.9)

    def match(self, sim, center_xy, radius, tau, refine_radius):
        center = torch.as_tensor(center_xy, dtype=torch.float32)
        self.centers.append(center.cpu().numpy())
        score = torch.full((len(center),), 0.9)
        return center, score


class _Features:
    def __init__(self, feature_map):
        self.feature_map = feature_map

    def extract(self, video):
        return self.feature_map


def test_lifted3d_tracks_official_query_before_and_after_query(tmp_path):
    video = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    queries = np.array([[1, 1, 1]], dtype=np.float32)
    sample = {"name": "tiny", "video": video, "queries": queries}
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = 5
    depth_estimator = _DepthEstimator(poses)
    tracker = Lifted3D(_ForwardTracker(), depth_estimator, cache_dir=tmp_path)

    tracks, visible = tracker.track_sample(sample)
    cached_tracks, cached_visible = tracker.track_sample(sample)
    world_tracks, world_visible = tracker.track_sample_world(sample)

    assert tracks.shape == (3, 1, 3)
    assert visible[:, 0].all()
    np.testing.assert_allclose(tracks[:, 0], [[1, 1, 2]] * 3)
    np.testing.assert_allclose(world_tracks[:, 0], [[6, 1, 2]] * 3)
    np.testing.assert_array_equal(world_visible, visible)
    np.testing.assert_array_equal(cached_tracks, tracks)
    np.testing.assert_array_equal(cached_visible, visible)
    assert depth_estimator.estimate_count == 1


def test_dino_cv_projects_world_prediction_into_target_camera(monkeypatch, tmp_path):
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 1
    depth_estimator = _DepthEstimator(poses)
    feature_map = _FeatureMap()
    monkeypatch.setattr(
        "src.tracking.dino_cv_3d.DinoFeatures",
        lambda **kwargs: _Features(feature_map),
    )
    tracker = DinoConstantVelocity3DTracker(
        depth_estimator=depth_estimator, cache_dir=tmp_path / "cv"
    )
    sample = {
        "name": "tiny",
        "video": np.zeros((2, 4, 4, 3), dtype=np.uint8),
        "queries": np.array([[0, 1, 1]], dtype=np.float32),
    }

    tracks, visible = tracker.track_sample(sample)

    np.testing.assert_allclose(feature_map.centers[0], [[0, 1]])
    np.testing.assert_allclose(tracks[1, 0], [0, 1, 2])
    assert visible[:, 0].all()
    world_tracks, world_visible = tracker.track_sample_world(sample)
    np.testing.assert_allclose(world_tracks[1, 0], [1, 1, 2])
    np.testing.assert_array_equal(world_visible, visible)

    backward_map = _FeatureMap()
    monkeypatch.setattr(
        "src.tracking.dino_cv_3d.DinoFeatures",
        lambda **kwargs: _Features(backward_map),
    )
    backward_tracker = DinoConstantVelocity3DTracker(
        depth_estimator=depth_estimator, cache_dir=tmp_path / "backward"
    )
    backward_sample = {
        "name": "tiny-backward",
        "video": sample["video"],
        "queries": np.array([[1, 1, 1]], dtype=np.float32),
    }

    backward_tracks, backward_visible = backward_tracker.track_sample(
        backward_sample
    )

    np.testing.assert_allclose(backward_map.centers[0], [[2, 1]])
    np.testing.assert_allclose(backward_tracks[0, 0], [2, 1, 2])
    assert backward_visible[:, 0].all()
