"""Stock VGGT tracking behind the shared TAP-Vid 2D interface."""
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

from scripts.run_vggt import configure_device, load_memory_efficient
from scripts.vggt_inputs import preprocess_frames
from src.tracking.base import Tracker2D, track_query_suffixes


class VGGTTracker2D(Tracker2D):
    name = "vggt"

    def __init__(self, device="cuda", vggt_root=None, checkpoint=None):
        checkout = Path(vggt_root) if vggt_root is not None else Path(__file__).resolve().parents[3] / "vggt"
        checkout = checkout.expanduser().resolve()
        if not (checkout / "vggt/models/vggt.py").is_file():
            raise FileNotFoundError(f"VGGT checkout missing at {checkout}; use --vggt-root PATH.")
        sys.path.insert(0, str(checkout))

        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images

        self.device, self.amp_dtype = configure_device(device)
        default_checkpoint = Path(torch.hub.get_dir()) / "checkpoints/model.pt"
        self.checkpoint = (Path(checkpoint).expanduser() if checkpoint is not None else default_checkpoint).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Cached VGGT checkpoint missing at {self.checkpoint}; use --checkpoint PATH.")
        self._model_class = VGGT
        self._preprocess = load_and_preprocess_images
        self._model = None

    def _infer(self, images, query_xy):
        import torch

        if self._model is None:
            self._model = load_memory_efficient(self._model_class, self.checkpoint, self.device)
        context = torch.autocast(device_type="cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()
        with torch.inference_mode(), context:
            query = torch.as_tensor(query_xy, dtype=torch.float32, device=self.device)
            result = self._model(images.to(self.device), query_points=query)
            tracks = result["track"][0].float().cpu().numpy()
            scores = result["vis"][0].float().cpu().numpy()
        return tracks, np.isfinite(scores) & (scores > 0.5)

    def track(self, video, queries):
        """Use each point's own reference frame and return original-image pixel tracks."""
        images, transform = preprocess_frames(video, self._preprocess)
        source_h, source_w = transform["source_hw"]
        resized_h, resized_w = transform["resized_hw"]
        input_h, input_w = transform["input_hw"]
        scale = np.array([resized_w / source_w, resized_h / source_h])
        offset = np.array([0, transform["crop_top"]])
        queries = np.asarray(queries)
        if queries.ndim != 2 or queries.shape[1] != 3:
            raise ValueError("Queries must have shape (N, 3) with rows (frame, x, y).")
        xy = queries[:, 1:] * scale - offset
        outside = ~((xy >= 0) & (xy < [input_w, input_h])).all(axis=1)
        if np.any(outside):
            ids = np.flatnonzero(outside).tolist()
            raise ValueError(f"VGGT crop excludes query rows {ids}. Choose a window with in-crop queries; none were silently dropped.")

        def track_suffix(start, local_queries):
            query_xy = local_queries[:, 1:] * scale - offset
            tracks, visible = self._infer(images[start:], query_xy)
            return (tracks + offset) / scale, visible

        return track_query_suffixes(len(video), queries, track_suffix)
