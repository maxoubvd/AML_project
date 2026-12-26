"""DINOv3 matching guided by constant velocity in world coordinates."""

import numpy as np

from src.models.baselines.dino_features import DinoFeatures, query_descriptors
from src.tracking.base import Tracker3D
from src.tracking.lifted import (
    _check_intrinsics_source,
    _dataset_intrinsics,
    _depth_geometry,
)
from src.tracking.lifting import camera_to_world, lift_tracks


class DinoConstantVelocity3DTracker(Tracker3D):
    """Track with DINOv3 matching around a projected 3D world-space prediction.

    Each query is lifted at its official query frame, then transformed to world
    coordinates with ``cam_to_world``. Constant velocity is maintained in that
    world frame. Before matching each adjacent frame, the predicted world point
    is transformed into the target camera and projected with that frame's
    intrinsics; DINOv3 searches only within ``search_radius`` patches of this
    projected location. The same procedure runs in both temporal directions
    because TAPVid-3D's official queries are not all at frame zero.

    Returned tracks remain in the camera coordinate system of each frame.

    Lifting uses the dataset intrinsics by default (``intrinsics_source=
    "dataset"``), as the TAPVid-3D baselines do; ``"estimated"`` uses the
    depth estimator's own intrinsics instead (ablation).
    """

    name = "dino_cv_3d"
    needs_sample = True

    def __init__(
        self,
        vis_threshold=0.75,
        search_radius=6,
        tau=0.01,
        refine_radius=1,
        cache_dir="cache/depth",
        depth_estimator=None,
        intrinsics_source="dataset",
        **feature_kwargs,
    ):
        self.intrinsics_source = _check_intrinsics_source(intrinsics_source)
        self.vis_threshold = vis_threshold
        self.search_radius = search_radius
        self.tau = tau
        self.refine_radius = refine_radius
        self.cache_dir = cache_dir
        if depth_estimator is None:
            from src.models.depth.vggt_depth import VGGTDepth
            depth_estimator = VGGTDepth()
        self.depth_estimator = depth_estimator
        self.features = DinoFeatures(**feature_kwargs)

    def track(self, video, queries, intrinsics):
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

    def _track_with_geometry(self, video, queries, geometry):
        depth, intrinsics, cam_to_world = geometry
        frame_count, height, width = video.shape[:3]
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape (N, 3) in (t, x, y) order")
        if not np.isfinite(queries).all():
            raise ValueError("queries must contain only finite coordinates")
        if not np.equal(queries[:, 0], np.floor(queries[:, 0])).all():
            raise ValueError("query frame indices must be integers")
        query_times = queries[:, 0].astype(int)
        if np.any(query_times < 0) or np.any(query_times >= frame_count):
            raise ValueError("Query frame is outside the video")

        fmap = self.features.extract(video)
        descriptors = query_descriptors(fmap, queries)
        query_positions = queries[:, 1:]
        query_visibility = np.zeros((frame_count, len(queries)), dtype=bool)
        query_visibility[query_times, np.arange(len(queries))] = True
        repeated_positions = np.broadcast_to(
            query_positions, (frame_count, len(queries), 2)
        )
        seed_camera = lift_tracks(
            repeated_positions, query_visibility, depth, intrinsics
        )[query_times, np.arange(len(queries))]
        seed_valid = (
            np.isfinite(seed_camera).all(axis=-1) & (seed_camera[:, 2] > 0)
        )

        rotation = cam_to_world[query_times, :3, :3]
        translation = cam_to_world[query_times, :3, 3]
        seed_world = np.einsum("nij,nj->ni", rotation, seed_camera) + translation
        seed_valid &= np.isfinite(seed_world).all(axis=-1)

        tracks = np.zeros((frame_count, len(queries), 3), dtype=np.float32)
        visible = np.zeros((frame_count, len(queries)), dtype=bool)
        tracks[query_times, np.arange(len(queries))] = np.where(
            seed_valid[:, None], seed_camera, 0
        )
        visible[query_times, np.arange(len(queries))] = seed_valid

        query_pixels = query_positions.copy()
        for direction in (1, -1):
            world = seed_world.copy()
            velocity = np.zeros_like(world)
            current_pixels = query_pixels.copy()
            if direction == 1:
                sources = range(frame_count - 1)
            else:
                sources = range(frame_count - 1, 0, -1)

            for source in sources:
                target = source + direction
                if direction == 1:
                    active = (query_times <= source) & seed_valid
                else:
                    active = (query_times >= source) & seed_valid
                indices = np.flatnonzero(active)
                if not len(indices):
                    continue

                predicted_world = world[indices] + direction * velocity[indices]
                target_rotation = cam_to_world[target, :3, :3]
                target_translation = cam_to_world[target, :3, 3]
                predicted_camera = (
                    predicted_world - target_translation
                ) @ target_rotation
                z = predicted_camera[:, 2]
                safe_z = np.where(np.isfinite(z) & (z > 0), z, 1)
                projected = np.empty((len(indices), 2), dtype=np.float32)
                projected[:, 0] = (
                    predicted_camera[:, 0] / safe_z * intrinsics[target, 0]
                    + intrinsics[target, 2]
                )
                projected[:, 1] = (
                    predicted_camera[:, 1] / safe_z * intrinsics[target, 1]
                    + intrinsics[target, 3]
                )
                projection_valid = np.isfinite(projected).all(axis=-1) & (z > 0)
                projected[~projection_valid] = current_pixels[indices[~projection_valid]]
                projected[:, 0] = np.clip(projected[:, 0], 0, width - 1)
                projected[:, 1] = np.clip(projected[:, 1], 0, height - 1)

                xy, score = fmap.match(
                    fmap.similarity(target, descriptors[indices]),
                    center_xy=projected,
                    radius=self.search_radius,
                    tau=self.tau,
                    refine_radius=self.refine_radius,
                )
                matched_pixels = xy.detach().cpu().numpy()
                confident = (score >= self.vis_threshold).detach().cpu().numpy()

                observed_camera = lift_tracks(
                    matched_pixels[None],
                    np.ones((1, len(indices)), dtype=bool),
                    depth[target : target + 1],
                    intrinsics[target : target + 1],
                )[0]
                observed_valid = (
                    np.isfinite(observed_camera).all(axis=-1)
                    & (observed_camera[:, 2] > 0)
                )
                accepted = confident & observed_valid
                observed_world = (
                    observed_camera @ target_rotation.T + target_translation
                )

                previous_world = world[indices].copy()
                world[indices] = predicted_world
                world[indices[accepted]] = observed_world[accepted]
                if accepted.any():
                    velocity[indices[accepted]] = (
                        observed_world[accepted] - previous_world[accepted]
                    ) / direction

                current_camera = (
                    world[indices] - target_translation
                ) @ target_rotation
                tracks[target, indices] = current_camera
                visible[target, indices] = accepted
                current_pixels[indices] = np.where(
                    accepted[:, None], matched_pixels, projected
                )

        return tracks, visible
