import numpy as np
import sys
import subprocess
import tempfile

from pathlib import Path
from src.tracking.base import Tracker3D


class D4RT(Tracker3D):
    name = "d4rt"

    def __init__(self):
        self.root = Path(__file__).resolve().parents[2]
        self.model_root = self.root / "Open-d4rt"

        self.checkpoint_dir = (
            self.model_root
            / "checkpoints"
            / "OpenD4RT_32CLIP_9Dataset_NoAUG"
        )

        self.config = self.checkpoint_dir / "model.yaml"
        self.checkpoint = self.checkpoint_dir / "opend4rt.ckpt"

        if not self.config.is_file():
            raise FileNotFoundError(self.config)

        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)

    def track(self, video, queries, intrinsics):

        original_h, original_w = video.shape[1:3]

        query_src = queries[:, 0].astype(np.int64)
        query_uv = queries[:, 1:].astype(np.float32)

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
                intrinsics=intrinsics,
                aspect_ratio=original_w / original_h,
            )

            worker_code = """
import sys
import numpy as np
import torch

from src.core import load_yaml_config, load_checkpoint
from src.model import build_model
from infer_track_3d import (
    _infer_tracks,
    _resize_video,
    _unwrap_state_dict,
)

input_path, output_path, config_path, ckpt_path = sys.argv[1:]

with np.load(input_path) as data:
    video = data["video"]
    query_uv = data["query_uv"]
    query_src = data["query_src"]
    aspect_ratio = float(data["aspect_ratio"])

cfg = load_yaml_config(config_path)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(cfg["model"]).eval()

payload = load_checkpoint(ckpt_path, map_location="cpu")
state_dict = _unwrap_state_dict(payload)

if not state_dict:
    raise RuntimeError("No model weights found")

load_result = model.load_state_dict(state_dict, strict=False)

print("Missing keys:", len(load_result.missing_keys))
print("Unexpected keys:", len(load_result.unexpected_keys))

model = model.to(device).eval()

image_size = cfg.get_path(
    "model.input.image_size", [256, 256]
)

video_resized = _resize_video(
    video,
    image_hw=(int(image_size[0]), int(image_size[1])),
)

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

tracks = pred["tracks_xyz_local"].transpose(1, 0, 2)
visible = pred["tracks_visibility"].T

np.savez_compressed(
    output_path,
    tracks=tracks,
    visible=visible,
)
"""

            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    worker_code,
                    str(input_path),
                    str(output_path),
                    str(self.config),
                    str(self.checkpoint),
                ],
                cwd=str(self.model_root),
                check=True,
            )

            with np.load(output_path) as result:
                tracks = result["tracks"]
                visible = result["visible"].astype(bool)

        return tracks, visible