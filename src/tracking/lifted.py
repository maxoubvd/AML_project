"""Adapters for lifting existing 2D trackers into camera-frame 3D tracks."""

import numpy as np

from src.models.depth.cache import estimate_cached
from src.tracking.base import Tracker3D
from src.tracking.lifting import camera_to_world, lift_tracks


INTRINSICS_SOURCES = ("dataset", "estimated")


def _check_intrinsics_source(source):
    if source not in INTRINSICS_SOURCES:
        raise ValueError(
            f"intrinsics_source must be one of {INTRINSICS_SOURCES}, got {source!r}"
        )
    return source


def _dataset_intrinsics(source, intrinsics):
    """Return the benchmark intrinsics to lift with, or None for the estimated ones.

    TAPVid-3D gives the camera intrinsics with every sample, and its own
    "2D tracker + depth" baselines unproject with them (Sec. 4 of the paper).
    The estimator's focal can be far off: on Panoptic Studio juggle_5, VGGT
    predicts fx ~ 668 px against 466 px for the dataset, which stretches z
    against x/y; the global median rescaling of the metric cannot undo that.
    """
    if source == "estimated":
        return None
    if intrinsics is None:
        raise ValueError(
            "intrinsics_source='dataset' needs the sample intrinsics (fx, fy, cx, cy)"
        )
    return intrinsics


def _depth_geometry(depth_estimator, video, sequence, cache_dir,
                    dataset_intrinsics=None):
    """Depth, per-frame intrinsics and camera-to-world poses for one video.

    When ``dataset_intrinsics`` (fx, fy, cx, cy) is given, it replaces the
    estimator's intrinsics for every frame; depth and poses are unchanged.
    """
    if sequence is None:
        geometry = depth_estimator.estimate(video)
    else:
        geometry = estimate_cached(
            depth_estimator, video, sequence, cache_dir=cache_dir
        )

    frame_count, height, width = video.shape[:3]
    depth = np.asarray(geometry["depth"])
    intrinsics = np.asarray(geometry["intrinsics"])
    cam_to_world = np.asarray(geometry["cam_to_world"])

    if depth.shape != (frame_count, height, width):
        raise ValueError(
            f"Depth shape {depth.shape} does not match video "
            f"{(frame_count, height, width)}"
        )
    if intrinsics.shape != (frame_count, 4):
        raise ValueError("Depth-estimator intrinsics must have shape (T, 4)")
    if cam_to_world.shape != (frame_count, 4, 4):
        raise ValueError("Depth-estimator poses must have shape (T, 4, 4)")
    if (
        not np.isfinite(intrinsics).all()
        or not np.isfinite(cam_to_world).all()
        or np.any(intrinsics[:, :2] <= 0)
    ):
        raise ValueError("Depth-estimator camera geometry is invalid")

    if dataset_intrinsics is not None:
        k = np.asarray(dataset_intrinsics, dtype=np.float64).reshape(-1)
        if k.shape != (4,) or not np.isfinite(k).all() or np.any(k[:2] <= 0):
            raise ValueError("Dataset intrinsics must be finite (fx, fy, cx, cy) with fx, fy > 0")
        intrinsics = np.tile(k, (frame_count, 1))

    return depth, intrinsics, cam_to_world


def _track_bidirectionally(tracker_2d, video, queries):
    """Run forward-only 2D trackers in both temporal directions."""
    frame_count = len(video)
    queries = np.asarray(queries)
    if queries.ndim != 2 or queries.shape[1] != 3:
        raise ValueError("queries must have shape (N, 3) in (t, x, y) order")
    if not np.isfinite(queries).all():
        raise ValueError("queries must contain only finite coordinates")
    if not np.equal(queries[:, 0], np.floor(queries[:, 0])).all():
        raise ValueError("query frame indices must be integers")
    query_times = queries[:, 0].astype(int)
    if np.any(query_times < 0) or np.any(query_times >= frame_count):
        raise ValueError("Query frame is outside the video")

    forward_tracks, forward_visible = tracker_2d.track(video, queries)
    reversed_video = np.ascontiguousarray(video[::-1])
    reversed_queries = np.asarray(queries).copy()
    reversed_queries[:, 0] = frame_count - 1 - query_times
    backward_tracks, backward_visible = tracker_2d.track(
        reversed_video, reversed_queries
    )

    expected_tracks = (frame_count, len(queries), 2)
    expected_visible = expected_tracks[:2]
    if np.shape(forward_tracks) != expected_tracks:
        raise ValueError(
            f"2D tracker returned invalid tracks shape: {np.shape(forward_tracks)}"
        )
    if np.shape(backward_tracks) != expected_tracks:
        raise ValueError(
            f"2D tracker returned invalid tracks shape: {np.shape(backward_tracks)}"
        )
    if np.shape(forward_visible) != expected_visible:
        raise ValueError(
            f"2D tracker returned invalid visibility shape: {np.shape(forward_visible)}"
        )
    if np.shape(backward_visible) != expected_visible:
        raise ValueError(
            f"2D tracker returned invalid visibility shape: {np.shape(backward_visible)}"
        )

    tracks = np.asarray(forward_tracks, dtype=np.float32).copy()
    visible = np.asarray(forward_visible, dtype=bool).copy()
    before_query = np.arange(frame_count)[:, None] < query_times[None, :]
    reversed_indices = frame_count - 1 - np.arange(frame_count)
    reversed_tracks = np.asarray(backward_tracks)[reversed_indices]
    reversed_visibility = np.asarray(backward_visible)[reversed_indices]
    tracks[before_query] = reversed_tracks[before_query]
    visible[before_query] = reversed_visibility[before_query]
    return tracks, visible


class Lifted3D(Tracker3D):
    """Wrap a forward 2D tracker and lift its tracks with a shared depth source.

    The depth estimator's depth, per-frame intrinsics, and camera poses are
    loaded from ``cache/depth/<estimator.name>/<sequence>.npz`` when called
    through ``track_sample``. The lifted points are already expressed in each
    frame's camera coordinates, as required by TAPVid-3D; camera poses are not
    applied to these outputs. The existing 2D tracker is run on the original
    and reversed video so official queries at arbitrary frames have predictions
    on both sides of their query time.

    Lifting uses the dataset intrinsics by default (``intrinsics_source=
    "dataset"``), as the TAPVid-3D baselines do; ``"estimated"`` uses the
    depth estimator's own intrinsics instead (ablation).
    """

    needs_sample = True

    def __init__(self, tracker_2d, depth_estimator, cache_dir="cache/depth",
                 intrinsics_source="dataset"):
        self.intrinsics_source = _check_intrinsics_source(intrinsics_source)
        self.tracker_2d = tracker_2d
        self.depth_estimator = depth_estimator
        self.cache_dir = cache_dir
        self.name = f"{tracker_2d.name}_depth"

    def _track_with_geometry(self, video, queries, geometry):
        depth, intrinsics, _ = geometry
        tracks_2d, visible_2d = _track_bidirectionally(
            self.tracker_2d, video, queries
        )
        tracks_3d = lift_tracks(tracks_2d, visible_2d, depth, intrinsics)
        valid = (
            np.isfinite(tracks_3d).all(axis=-1)
            & (tracks_3d[..., 2] > 0)
        )
        visible = visible_2d & valid
        tracks_3d = np.where(np.isfinite(tracks_3d), tracks_3d, 0)
        return tracks_3d.astype(np.float32), visible

    def track(self, video, queries, intrinsics):
        """Track directly; `intrinsics` are the dataset (fx, fy, cx, cy)."""
        video = np.asarray(video)
        geometry = _depth_geometry(
            self.depth_estimator, video, None, self.cache_dir,
            dataset_intrinsics=_dataset_intrinsics(
                self.intrinsics_source, intrinsics
            ),
        )
        return self._track_with_geometry(video, queries, geometry)

    def track_sample(self, sample):
        video = np.asarray(sample["video"])
        geometry = _depth_geometry(
            self.depth_estimator,
            video,
            sample["name"],
            self.cache_dir,
            dataset_intrinsics=_dataset_intrinsics(
                self.intrinsics_source, sample.get("intrinsics")
            ),
        )
        return self._track_with_geometry(video, sample["queries"], geometry)

    def track_sample_world(self, sample):
        """Return world-frame trajectories for visualization, with visibility.

        ``track_sample`` remains the evaluator entry point and returns camera
        coordinates. World-frame values for invisible points must be masked
        using the returned visibility array.
        """
        video = np.asarray(sample["video"])
        geometry = _depth_geometry(
            self.depth_estimator,
            video,
            sample["name"],
            self.cache_dir,
            dataset_intrinsics=_dataset_intrinsics(
                self.intrinsics_source, sample.get("intrinsics")
            ),
        )
        tracks_camera, visible = self._track_with_geometry(
            video, sample["queries"], geometry
        )
        return camera_to_world(tracks_camera, geometry[2]), visible
