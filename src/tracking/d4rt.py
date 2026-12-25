
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.tracking.base import Tracker2D, Tracker3D


class _D4RTRunner:
    """Shared Open-D4RT setup and subprocess inference."""

    def __init__(self):
        self.root = Path(__file__).resolve().parents[2]
        self.model_root = self.root / "third_party" / "Open-d4rt"

        self.checkpoint_dir = (
            self.model_root / "checkpoints" / "OpenD4RT_32CLIP_9Dataset_NoAUG"
        )
        self.config = self.checkpoint_dir / "model.yaml"
        self.checkpoint = self.checkpoint_dir / "opend4rt.ckpt"

        if not self.config.is_file():
            raise FileNotFoundError(self.config)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)

        self.last_run_diagnostics = {}

    def run(self, video, queries, output_kind):
        original_h, original_w = video.shape[1:3]

        query_src = queries[:, 0].astype(np.int64)
        query_uv = queries[:, 1:].astype(np.float32).copy()

        query_uv[:, 0] /= max(original_w - 1, 1)
        query_uv[:, 1] /= max(original_h - 1, 1)
        query_uv = np.clip(query_uv, 0.0, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.npz"
            output_path = Path(tmp) / "output.npz"

            np.savez_compressed(
                input_path,
                video=video,
                query_uv=query_uv,
                query_src=query_src,
                aspect_ratio=original_w / original_h,
            )

            worker_code = """
import sys
import numpy as np
import torch
import json
import os
import time
import infer_track_3d as tracking_impl

from src.core import load_yaml_config, load_checkpoint
from src.model import build_model
from infer_track_3d import (
    _infer_tracks,
    _resize_video,
    _unwrap_state_dict,
)

input_path, output_path, config_path, ckpt_path, output_kind = sys.argv[1:]

with np.load(input_path) as data:
    video = data["video"]
    query_uv = data["query_uv"]
    query_src = data["query_src"]
    aspect_ratio = float(data["aspect_ratio"])

cfg = load_yaml_config(config_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
single_clip_control = os.environ.get("D4RT_SHORT_CLIP_CONTROL") == "1"
if single_clip_control and device != "cuda":
    raise RuntimeError("Short-clip control requires CUDA; refusing CPU fallback")

model = build_model(cfg["model"]).eval()

payload = load_checkpoint(ckpt_path, map_location="cpu")
state_dict = _unwrap_state_dict(payload)

if not state_dict:
    raise RuntimeError("No model weights found")

load_result = model.load_state_dict(state_dict, strict=False)

print("Missing keys:", len(load_result.missing_keys))
print("Unexpected keys:", len(load_result.unexpected_keys))
if single_clip_control and (load_result.missing_keys or load_result.unexpected_keys):
    raise RuntimeError("Unexpected checkpoint key mismatch in short-clip control")

model = model.to(device).eval()

image_size = cfg.get_path("model.input.image_size", [256, 256])
video_resized = _resize_video(
    video,
    image_hw=(int(image_size[0]), int(image_size[1])),
)

diagnostics = {"device": device, "single_clip_control": single_clip_control}
if single_clip_control:
    clip_frames = int(model.query_embedder.max_frames)
    if clip_frames != 32 or not 3 <= len(video_resized) <= clip_frames:
        raise RuntimeError("Short-clip control input exceeds the 32-frame model clip")
    calls = {"full_clip": 0, "anchor_clip": 0}
    original_full_clip = tracking_impl._run_full_clip_queries

    def observed_full_clip(**kwargs):
        calls["full_clip"] += 1
        print("Observed _run_full_clip_queries: T=" + str(len(video_resized)), flush=True)
        return original_full_clip(**kwargs)

    def reject_anchor_clip(*args, **kwargs):
        calls["anchor_clip"] += 1
        raise RuntimeError("Unexpected temporal anchor assembly in short-clip control")

    tracking_impl._run_full_clip_queries = observed_full_clip
    tracking_impl._make_anchor_clip_indices = reject_anchor_clip
    diagnostics.update(
        frames=len(video_resized),
        clip_frames=clip_frames,
        queries=len(query_uv),
        query_chunk_size=512,
    )

inference_started = time.perf_counter()
pred = _infer_tracks(
    model=model,
    video_model_rgb=video_resized,
    native_aspect_ratio=aspect_ratio,
    query_uv_norm=query_uv,
    query_chunk_size=512,
    query_src_indices_global=query_src,
    umeyama_slide_window=False,
    umeyama_slide_window_dense=False,
)

if single_clip_control:
    torch.cuda.synchronize()
    if calls != {"full_clip": 1, "anchor_clip": 0}:
        raise RuntimeError("Unexpected inference path counts: " + str(calls))
    diagnostics.update(observed_path="_run_full_clip_queries", **calls)

diagnostics["inference_seconds"] = time.perf_counter() - inference_started
print("D4RT execution: " + json.dumps(diagnostics), flush=True)

if output_kind == "2d":
    tracks = pred["tracks_uv_norm"].transpose(1, 0, 2)
else:
    tracks = pred["tracks_xyz_local"].transpose(1, 0, 2)

visible = pred["tracks_visibility"].T

np.savez_compressed(
    output_path,
    tracks=tracks,
    visible=visible,
    execution_json=json.dumps(diagnostics),
)
"""

            worker_env = os.environ.copy()
            if getattr(self, "require_single_clip", False):
                worker_env["D4RT_SHORT_CLIP_CONTROL"] = "1"
            worker_env["PYTHONUNBUFFERED"] = "1"

            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    worker_code,
                    str(input_path),
                    str(output_path),
                    str(self.config),
                    str(self.checkpoint),
                    output_kind,
                ],
                cwd=str(self.model_root),
                check=True,
                env=worker_env,
            )

            with np.load(output_path) as result:
                tracks = result["tracks"]
                visible = result["visible"].astype(bool)
                self.last_run_diagnostics = json.loads(
                    str(result["execution_json"])
                )

        return tracks, visible


class D4RT(Tracker3D):
    """D4RT tracker returning 3D camera-coordinate tracks."""

    name = "d4rt"

    def __init__(self):
        self.runner = _D4RTRunner()
        self.checkpoint = self.runner.checkpoint  # hashed by scripts/check_d4rt_short_clips.py
        self.last_run_diagnostics = {}

    def track(self, video, queries, intrinsics):
        self.runner.require_single_clip = getattr(
            self, "require_single_clip", False
        )
        tracks, visible = self.runner.run(video, queries, "3d")
        self.last_run_diagnostics = self.runner.last_run_diagnostics
        return tracks, visible


class D4RTTracker2D(Tracker2D):
    """D4RT tracker returning native 2D predictions in pixel coordinates."""

    name = "d4rt"

    def __init__(self):
        self.runner = _D4RTRunner()
        self.last_run_diagnostics = {}

    def track(self, video, queries):
        self.runner.require_single_clip = getattr(
            self, "require_single_clip", False
        )
        tracks_norm, visible = self.runner.run(video, queries, "2d")

        height, width = video.shape[1:3]
        scale = np.array(
            [max(width - 1, 1), max(height - 1, 1)],
            dtype=np.float32,
        )

        tracks = tracks_norm * scale
        self.last_run_diagnostics = self.runner.last_run_diagnostics
        return tracks, visible
