"""D4RT with the Step 4 fine-tuned decoder, as 2D and 3D trackers.

These trackers run Open-D4RT in-process (``src/models/d4rt_inprocess.py``)
and apply a checkpoint from ``scripts/train_d4rt_lora.py`` on top of the stock
weights: the trained 2D and visibility heads and, for the LoRA runs, the LoRA
update folded into the decoder weights.

Inference is Open-D4RT's own ``_infer_tracks`` (``infer_track_3d.py``), the
function behind the stock ``d4rt`` trackers of ``src/tracking/d4rt.py``. A
video longer than the 32-frame model clip is covered by one clip per target
frame (the query frame plus the frames just before the target), and every query
is decoded once per frame. ``d4rt_long_video.py`` runs those clips with partial
results saved in ``cache/d4rt_tracks``, so an interrupted run resumes. Queries are normalised by (W - 1, H - 1) and the
video resized to 256x256 exactly as in that wrapper, and inference uses fp16
autocast as in our gate run.

With ``checkpoint=None`` the model is the stock one: the ``d4rt_stock`` rows
are the control for the fine-tuned rows, computed by the same code.
"""
from pathlib import Path

import numpy as np
import torch

from src.models.d4rt_finetune import load_finetuned
from src.models.d4rt_inprocess import REPO_ROOT, WEIGHTS, attach_open_d4rt, load_d4rt
from src.tracking.base import Tracker2D, Tracker3D
from src.tracking.d4rt_long_video import infer_long_video

CHECKPOINTS = REPO_ROOT / "checkpoints" / "d4rt_lora"
QUERY_CHUNK = 512
TRACK_CACHE = REPO_ROOT / "cache" / "d4rt_tracks"


class _D4RTInProcess:
    def __init__(self, checkpoint=None):
        if not torch.cuda.is_available():
            raise RuntimeError("D4RT in-process inference needs CUDA.")
        self.device = torch.device("cuda")
        self.model = load_d4rt(device=self.device)
        self.checkpoint = None
        if checkpoint is not None:
            checkpoint = Path(checkpoint)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{checkpoint} missing; train it with scripts.train_d4rt_lora.")
            info = load_finetuned(self.model, checkpoint, merge=True)
            self.checkpoint = checkpoint
            print(f"Loaded {checkpoint.name}: mode {info['mode']}, rank {info['rank']}, "
                  f"saved at step {info['extra'].get('step')}", flush=True)
        attach_open_d4rt()
        import infer_track_3d
        self.impl = infer_track_3d

    def _model_id(self):
        """Identify the weights by file name, size and date (hashing 5 GB is slow)."""
        files = [WEIGHTS] + ([self.checkpoint] if self.checkpoint else [])
        return [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]

    def run(self, video, queries):
        height, width = video.shape[1:3]
        query_src = queries[:, 0].astype(np.int64)
        query_uv = queries[:, 1:].astype(np.float32).copy()
        query_uv[:, 0] /= max(width - 1, 1)
        query_uv[:, 1] /= max(height - 1, 1)
        query_uv = np.clip(query_uv, 0.0, 1.0)
        video_resized = self.impl._resize_video(video, image_hw=(256, 256))
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            if len(video) > self.impl._model_clip_frames(self.model):
                # Hours of computation on a TAPVid-3D sequence: save it as it goes.
                return infer_long_video(
                    self.impl, self.model, video_resized, width / height, query_uv, query_src,
                    QUERY_CHUNK, self._model_id(), TRACK_CACHE)
            return self.impl._infer_tracks(
                model=self.model,
                video_model_rgb=video_resized,
                native_aspect_ratio=width / height,
                query_uv_norm=query_uv,
                query_chunk_size=QUERY_CHUNK,
                query_src_indices_global=query_src,
                umeyama_slide_window=False,
                umeyama_slide_window_dense=False,
            )


class D4RTFinetuned2D(Tracker2D):
    """D4RT native 2D head (``uv_2d``), optionally with a fine-tuned decoder."""

    def __init__(self, checkpoint=None):
        self.runner = _D4RTInProcess(checkpoint)

    def track(self, video, queries):
        pred = self.runner.run(video, queries)
        height, width = video.shape[1:3]
        scale = np.array([max(width - 1, 1), max(height - 1, 1)], dtype=np.float32)
        tracks = pred["tracks_uv_norm"].transpose(1, 0, 2) * scale
        visible = pred["tracks_visibility"].T
        return tracks, visible


class D4RTFinetuned3D(Tracker3D):
    """D4RT 3D output in per-frame camera coordinates, optionally with a fine-tuned decoder.

    The 3D head is never trained, but LoRA changes the decoder features it
    reads, so this tracker measures what the 2D fine-tune costs in 3D.
    """

    def __init__(self, checkpoint=None):
        self.runner = _D4RTInProcess(checkpoint)

    def track(self, video, queries, intrinsics):
        pred = self.runner.run(video, queries)
        return pred["tracks_xyz_local"].transpose(1, 0, 2), pred["tracks_visibility"].T


def points_from_pixels(tracks_uv, depth, intrinsics):
    """Camera-frame points (..., 3) seen at pixels ``tracks_uv`` (..., 2) with the given depth (...)."""
    fx, fy, cx, cy = np.asarray(intrinsics, dtype=np.float64)
    return np.stack([(tracks_uv[..., 0] - cx) * depth / fx,
                     (tracks_uv[..., 1] - cy) * depth / fy, depth], axis=-1).astype(np.float32)


class D4RTDatasetIntrinsics3D(Tracker3D):
    """Stock D4RT with the dataset intrinsics, comparable with the "2D tracker + depth" rows.

    D4RT's native 3D points imply a camera of its own, whose focal length
    differs from the real one. Here both ingredients still come from D4RT, but
    the camera is the dataset's: the 2D output (``uv_2d``) gives the pixel, the
    Z of the native 3D output gives the depth, and the pinhole model gives X
    and Y. The D4RT paper (Table 4) also reports results with ground-truth
    intrinsics but does not describe how it uses them, so this is our own
    definition. Visibility is unchanged.
    """

    intrinsics_source = "dataset"

    def __init__(self):
        self.runner = _D4RTInProcess()

    def track(self, video, queries, intrinsics):
        pred = self.runner.run(video, queries)
        height, width = video.shape[1:3]
        tracks_uv = pred["tracks_uv_norm"].transpose(1, 0, 2) * [max(width - 1, 1), max(height - 1, 1)]
        depth = pred["tracks_xyz_local"][..., 2].T
        return points_from_pixels(tracks_uv, depth, intrinsics), pred["tracks_visibility"].T
