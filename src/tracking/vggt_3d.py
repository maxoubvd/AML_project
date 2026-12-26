import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models.vggt_setup import load_vggt_module
from src.models.vggt_utils import load_memory_efficient
from src.tracking.base import Tracker3D
from src.tracking.lifted import _check_intrinsics_source, _dataset_intrinsics
from src.tracking.lifting import lift_tracks


class VGGT3DTracker(Tracker3D):
    """Track official queries with VGGT and lift with cached VGGT geometry.

    The 2D tracks and the depth come from VGGT. Lifting uses the dataset
    intrinsics by default (``intrinsics_source="dataset"``), like the
    "2D tracker + depth" baselines and the TAPVid-3D baselines;
    ``"estimated"`` lifts with VGGT's own intrinsics (ablation). The
    checkpoint hash covers the cached VGGT geometry only, so saved query
    groups stay valid for both settings.
    """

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
        checkpoint_dir="results/checkpoints/vggt_3d",
        model=None,
        intrinsics_source="dataset",
        checkpoint=None,
        vggt_root=None,
    ):
        self.intrinsics_source = _check_intrinsics_source(intrinsics_source)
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
        self.checkpoint_dir = (
            None if checkpoint_dir is None else Path(checkpoint_dir)
        )
        self.model = model
        self.checkpoint = checkpoint
        self.vggt_root = vggt_root

    def _load_model(self):
        if self.model is None:
            checkpoint = self.checkpoint
            if checkpoint is None:
                checkpoint = os.getenv("VGGT_CHECKPOINT") or (
                    Path(torch.hub.get_dir()) / "checkpoints" / "model.pt"
                )
            checkpoint = Path(checkpoint).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"VGGT weights missing at {checkpoint}; set "
                    "VGGT_CHECKPOINT or pass checkpoint=PATH."
                )
            model_module = load_vggt_module(
                self.vggt_root
                if self.vggt_root is not None
                else os.getenv("VGGT_ROOT")
            )
            self.model = load_memory_efficient(
                model_module.VGGT, checkpoint, self.device
            )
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

        geometry_hash = self._hash_arrays(depth, intrinsics, cam_to_world)
        tracks_2d, visible_2d = self._track_2d(
            video,
            queries,
            sample_name=sample["name"],
            geometry_hash=geometry_hash,
        )
        lift_intrinsics = intrinsics
        dataset_k = _dataset_intrinsics(
            self.intrinsics_source, sample.get("intrinsics")
        )
        if dataset_k is not None:
            lift_intrinsics = np.tile(
                np.asarray(dataset_k, dtype=np.float64).reshape(4), (frame_count, 1)
            )
        tracks_camera = lift_tracks(
            tracks_2d, visible_2d, depth, lift_intrinsics
        )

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

    @staticmethod
    def _hash_arrays(*arrays):
        digest = hashlib.sha256()
        for value in arrays:
            array = np.ascontiguousarray(value)
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(json.dumps(array.shape).encode("ascii"))
            digest.update(memoryview(array).cast("B"))
        return digest.hexdigest()

    def _model_fingerprint(self):
        model = self.model
        config = getattr(model, "config", None)
        identity = {
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "name": getattr(config, "_name_or_path", None),
            "revision": getattr(config, "_commit_hash", None),
        }
        state = model.state_dict() if hasattr(model, "state_dict") else {}
        identity["state"] = [
            (name, tuple(tensor.shape), str(tensor.dtype))
            for name, tensor in state.items()
        ]

        if not identity["revision"]:
            digest = hashlib.sha256()
            for name, tensor in state.items():
                digest.update(name.encode("utf-8"))
                value = tensor.detach().reshape(-1).view(torch.uint8)
                digest.update(memoryview(value.cpu().contiguous().numpy()).cast("B"))
            identity["weights_sha256"] = digest.hexdigest()

        track_head = getattr(model, "track_head", None)
        identity["tracker_iterations"] = getattr(track_head, "iters", None)
        return identity

    @staticmethod
    def _atomic_write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temp_path = Path(output.name)
                json.dump(value, output, sort_keys=True, indent=2)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def _checkpoint_sample_dir(self, sample_name):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_name))
        sample_hash = hashlib.sha256(str(sample_name).encode("utf-8")).hexdigest()[:10]
        return self.checkpoint_dir / f"{safe_name}-{sample_hash}"

    @staticmethod
    def _format_duration(seconds):
        if seconds is None or not np.isfinite(seconds):
            return "--:--:--"
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @staticmethod
    def _group_checkpoint_path(directory, query_time):
        return directory / f"group_{query_time}.npz"

    def _save_group_checkpoint(
        self, path, fingerprint, query_time, point_indices,
        tracks, visible, duration,
    ):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temp_path = Path(output.name)
                np.savez(
                    output,
                    fingerprint=np.asarray(fingerprint),
                    query_time=np.asarray(query_time, dtype=np.int64),
                    point_indices=point_indices,
                    tracks=tracks,
                    visible=visible,
                    duration=np.asarray(duration, dtype=np.float64),
                )
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def _load_group_checkpoint(
        self, path, fingerprint, query_time, point_indices, frame_count,
    ):
        with np.load(path, allow_pickle=False) as checkpoint:
            if str(checkpoint["fingerprint"].item()) != fingerprint:
                raise ValueError(f"Incompatible VGGT group checkpoint: {path}")
            if int(checkpoint["query_time"].item()) != query_time:
                raise ValueError(f"Unexpected query group in checkpoint: {path}")
            saved_indices = checkpoint["point_indices"]
            if not np.array_equal(saved_indices, point_indices):
                raise ValueError(f"Unexpected query indices in checkpoint: {path}")
            tracks = checkpoint["tracks"]
            visible = checkpoint["visible"]
            expected_tracks = (frame_count, len(point_indices), 2)
            expected_visible = (frame_count, len(point_indices))
            if tracks.shape != expected_tracks or visible.shape != expected_visible:
                raise ValueError(f"Invalid array shapes in checkpoint: {path}")
            return (
                tracks,
                visible.astype(bool, copy=False),
                float(checkpoint["duration"].item()),
            )

    def _track_2d(self, video, queries, sample_name="sample", geometry_hash=None):
        started = time.monotonic()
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

        group_indices = {
            query_time: np.asarray(indices, dtype=np.int64)
            for query_time, indices in groups.items()
        }
        checkpoint_dir = None
        completed = {}
        durations = {}
        if self.checkpoint_dir is not None:
            checkpoint_dir = self._checkpoint_sample_dir(sample_name)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            signature = {
                "version": 1,
                "sample": str(sample_name),
                "video_sha256": self._hash_arrays(video),
                "queries_sha256": self._hash_arrays(queries),
                "geometry_sha256": geometry_hash,
                "model": self._model_fingerprint(),
                "tracking": {
                    "window": self.window,
                    "overlap": self.overlap,
                    "visibility_threshold": self.visibility_threshold,
                    "confidence_threshold": self.confidence_threshold,
                    "device": str(self.device),
                    "resized_size": resized_size,
                },
                "query_groups": {
                    str(query_time): indices.tolist()
                    for query_time, indices in group_indices.items()
                },
            }
            signature = json.loads(json.dumps(signature, sort_keys=True))
            manifest_path = checkpoint_dir / "manifest.json"
            if manifest_path.exists():
                with manifest_path.open(encoding="utf-8") as manifest_file:
                    saved_signature = json.load(manifest_file)
                if saved_signature != signature:
                    raise ValueError(
                        f"VGGT checkpoint is incompatible with this dataset, "
                        f"model, or tracking configuration: {checkpoint_dir}"
                    )
            elif any(checkpoint_dir.glob("group_*.npz")):
                raise RuntimeError(
                    f"VGGT group checkpoints exist without a manifest: {checkpoint_dir}"
                )
            else:
                self._atomic_write_json(manifest_path, signature)

            fingerprint = hashlib.sha256(
                json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            for query_time, indices in group_indices.items():
                group_path = self._group_checkpoint_path(checkpoint_dir, query_time)
                if group_path.exists():
                    group_tracks, group_visible, duration = self._load_group_checkpoint(
                        group_path,
                        fingerprint,
                        query_time,
                        indices,
                        frame_count,
                    )
                    completed[query_time] = (group_tracks, group_visible)
                    durations[query_time] = duration

        tracks = np.full(
            (frame_count, len(queries), 2), np.nan, dtype=np.float32
        )
        visible = np.zeros((frame_count, len(queries)), dtype=bool)
        original_size = (height, width)
        done = len(completed)
        total = len(group_indices)
        average_group_time = (
            sum(durations.values()) / len(durations) if durations else None
        )
        print(
            f"VGGT {sample_name}: groups {done}/{total}; "
            f"elapsed {self._format_duration(time.monotonic() - started)}; "
            f"ETA {self._format_duration(average_group_time * (total - done) if average_group_time is not None else None)}"
        )

        for query_time, point_indices in group_indices.items():
            if query_time in completed:
                group_tracks, group_visible = completed[query_time]
                tracks[:, point_indices] = group_tracks
                visible[:, point_indices] = group_visible
                continue

            group_started = time.monotonic()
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
            duration = time.monotonic() - group_started
            completed[query_time] = (
                tracks[:, point_indices].copy(),
                visible[:, point_indices].copy(),
            )
            if checkpoint_dir is not None:
                group_path = self._group_checkpoint_path(checkpoint_dir, query_time)
                self._save_group_checkpoint(
                    group_path,
                    fingerprint,
                    query_time,
                    point_indices,
                    tracks[:, point_indices],
                    visible[:, point_indices],
                    duration,
                )
            durations[query_time] = duration

            done += 1
            elapsed = time.monotonic() - started
            average_group_time = (
                sum(durations.values()) / len(durations) if durations else None
            )
            eta = (
                average_group_time * (total - done)
                if average_group_time is not None else None
            )
            print(
                f"VGGT {sample_name}: groups {done}/{total}; "
                f"elapsed {self._format_duration(elapsed)}; "
                f"ETA {self._format_duration(eta)}"
            )

        return tracks, visible

    def _autocast(self):
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=str(self.device).startswith("cuda"),
        )
