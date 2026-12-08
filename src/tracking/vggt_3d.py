from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.tracking.base import Tracker3D
from src.tracking.lifting import (
    camera_to_world,
    lift_tracks,
    world_to_camera,
)


class VGGT3DTracker(Tracker3D):
    """Track official queries with VGGT and lift with cached VGGT geometry."""

    name = "vggt_3d"
    needs_sample = True

    def __init__(
        self,
        cache_dir="cache/depth",
        device=None,
        window=8,
        overlap=2,
        visibility_threshold=0.5,
        confidence_threshold=0.5,
        model=None,
    ):
        if window < 2 or not 1 <= overlap < window:
            raise ValueError("Require window >= 2 and 1 <= overlap < window")
        if not 0 <= visibility_threshold <= 1:
            raise ValueError("visibility_threshold must be in [0, 1]")
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")

        self.cache_dir = Path(cache_dir)
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.window = window
        self.overlap = overlap
        self.visibility_threshold = visibility_threshold
        self.confidence_threshold = confidence_threshold
        self.model = model

    def _load_model(self):
        if self.model is None:
            from vggt.models.vggt import VGGT

            self.model = VGGT.from_pretrained(
                "facebook/VGGT-1B"
            ).to(self.device).eval()
            self.model.camera_head = None
            self.model.depth_head = None
            self.model.point_head = None

        if self.model.track_head is None:
            raise RuntimeError("VGGT tracking head is not available")

    def track(self, video, queries, intrinsics):
        raise NotImplementedError(
            "VGGT3DTracker requires a full TAPVid-3D sample; use track_sample"
        )

    def track_sample(self, sample):
        video = np.asarray(sample["video"])
        queries = np.asarray(sample["queries"], dtype=np.float64)
        gt_tracks = np.asarray(sample["gt_tracks"])

        if video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError("video must have shape (T, H, W, 3)")
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("queries must have shape (N, 3) in (t, x, y) order")
        if gt_tracks.ndim != 3 or gt_tracks.shape[0] != len(video):
            raise ValueError("gt_tracks must have shape (T, N, 3)")
        if gt_tracks.shape[1] != len(queries):
            raise ValueError(
                "Official query count must match the GT track count"
            )

        cache_path = self.cache_dir / "vggt" / f"{sample['name']}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(f"Missing VGGT cache: {cache_path}")

        with np.load(cache_path) as cache:
            depth = cache["depth"]
            intrinsics = cache["intrinsics"]
            cam_to_world = cache["cam_to_world"]

        frame_count, height, width = video.shape[:3]
        if depth.shape != (frame_count, height, width):
            raise ValueError(
                f"VGGT depth shape {depth.shape} does not match video "
                f"{(frame_count, height, width)}"
            )
        if intrinsics.shape != (frame_count, 4):
            raise ValueError("VGGT intrinsics must have shape (T, 4)")
        if cam_to_world.shape != (frame_count, 4, 4):
            raise ValueError("VGGT poses must have shape (T, 4, 4)")
        if not (
            np.isfinite(depth).all()
            and np.isfinite(intrinsics).all()
            and np.isfinite(cam_to_world).all()
        ):
            raise ValueError("VGGT cache contains non-finite values")
        if np.any(intrinsics[:, :2] <= 0):
            raise ValueError("VGGT focal lengths must be positive")

        tracks_2d, visible_2d = self._track_2d(video, queries)
        tracks_camera = lift_tracks(
            tracks_2d, visible_2d, depth, intrinsics
        )

        # VGGT's pose cache maps per-frame camera points to a common world
        # frame. Restore camera coordinates for evaluate_3d's convention.
        tracks_world = camera_to_world(tracks_camera, cam_to_world)
        tracks_camera = world_to_camera(tracks_world, cam_to_world)

        valid = np.isfinite(tracks_camera).all(axis=-1)
        visible = visible_2d & valid & (tracks_camera[..., 2] > 0)
        tracks_camera = np.where(np.isfinite(tracks_camera), tracks_camera, 0)
        return tracks_camera.astype(np.float32), visible

    @torch.inference_mode()
    def _resize_video(self, video, resized_size):
        frames = torch.from_numpy(np.ascontiguousarray(video))
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        frames = F.interpolate(
            frames,
            size=resized_size,
            mode="bilinear",
            align_corners=False,
        )
        return frames.to(device="cpu", dtype=torch.float16)

    @torch.inference_mode()
    def _track_window(self, resized_video, frame_indices, points,
                      original_size, resized_size):
        self._load_model()

        original_h, original_w = original_size
        resized_h, resized_w = resized_size
        points = np.asarray(points, dtype=np.float32).copy()
        points[:, 0] *= resized_w / original_w
        points[:, 1] *= resized_h / original_h
        query_points = torch.as_tensor(
            points, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        frame_indices = list(frame_indices)
        if not frame_indices:
            raise ValueError("Tracking window cannot be empty")
        images = resized_video[frame_indices].to(
            self.device, dtype=torch.float32
        ).unsqueeze(0)

        # VGGT assigns the first view a distinct reference-camera token.
        with self._autocast():
            tokens, patch_start_idx = self.model.aggregator(images)
            features = self.model.track_head.feature_extractor(
                tokens, images, patch_start_idx
            )
            coord_preds, vis_scores, conf_scores = (
                self.model.track_head.tracker(
                    query_points=query_points,
                    fmaps=features,
                    iters=self.model.track_head.iters,
                )
            )

        if conf_scores is None:
            raise RuntimeError("VGGT tracking head did not return confidence scores")

        coords = coord_preds[-1][0].float().cpu().numpy()
        visible = (
            (vis_scores[0] >= self.visibility_threshold)
            & (conf_scores[0] >= self.confidence_threshold)
        ).cpu().numpy()
        visible &= np.isfinite(coords).all(axis=-1)

        coords[..., 0] *= original_w / resized_w
        coords[..., 1] *= original_h / resized_h
        return coords, visible

    def _track_path(self, resized_video, direction, query_time, point_indices,
                    queries, tracks, visible, original_size, resized_size):
        frame_count = len(resized_video)
        if direction > 0:
            path = list(range(query_time, frame_count))
        else:
            path = list(range(query_time, -1, -1))

        step = self.window - self.overlap
        covered_boundary = None
        offset = 0
        while offset < len(path):
            frame_indices = path[offset:offset + self.window]
            anchor_frame = frame_indices[0]
            if offset == 0:
                points = queries[point_indices, 1:]
            else:
                points = tracks[anchor_frame, point_indices]

            coords, predicted_visible = self._track_window(
                resized_video,
                frame_indices,
                points,
                original_size,
                resized_size,
            )

            for local_index, frame in enumerate(frame_indices):
                is_new = (
                    covered_boundary is None
                    or (direction > 0 and frame > covered_boundary)
                    or (direction < 0 and frame < covered_boundary)
                )
                if is_new:
                    tracks[frame, point_indices] = coords[local_index]
                    visible[frame, point_indices] = predicted_visible[local_index]

            if direction > 0:
                covered_boundary = max(frame_indices)
            else:
                covered_boundary = min(frame_indices)

            if offset + self.window >= len(path):
                break
            offset += step

    def _track_2d(self, video, queries):
        frame_count, height, width = video.shape[:3]
        if frame_count == 0:
            raise ValueError("Cannot track an empty video")
        if not np.isfinite(queries).all():
            raise ValueError("Queries must be finite")

        query_times = np.rint(queries[:, 0]).astype(np.int64)
        if not np.allclose(queries[:, 0], query_times):
            raise ValueError("Official query times must be integer frame indices")
        if np.any(query_times < 0) or np.any(query_times >= frame_count):
            raise ValueError("Query time is outside the video")

        scale = 518 / max(height, width)
        resized_h = max(14, round(height * scale / 14) * 14)
        resized_w = max(14, round(width * scale / 14) * 14)
        resized_size = (resized_h, resized_w)

        self._load_model()
        resized_video = self._resize_video(video, resized_size)
        groups = {}
        for point_index, query_time in enumerate(query_times):
            groups.setdefault(int(query_time), []).append(point_index)

        tracks = np.full(
            (frame_count, len(queries), 2), np.nan, dtype=np.float32
        )
        visible = np.zeros((frame_count, len(queries)), dtype=bool)
        original_size = (height, width)

        for query_time, point_indices in groups.items():
            point_indices = np.asarray(point_indices, dtype=np.int64)
            self._track_path(
                resized_video,
                1,
                query_time,
                point_indices,
                queries,
                tracks,
                visible,
                original_size,
                resized_size,
            )
            if query_time > 0:
                self._track_path(
                    resized_video,
                    -1,
                    query_time,
                    point_indices,
                    queries,
                    tracks,
                    visible,
                    original_size,
                    resized_size,
                )

            visible[query_time, point_indices] = True

        return tracks, visible

    def _autocast(self):
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=str(self.device).startswith("cuda"),
        )
