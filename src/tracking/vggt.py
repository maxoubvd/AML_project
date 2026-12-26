"""Stock VGGT tracking behind the shared TAP-Vid 2D interface."""
from contextlib import nullcontext
import os
from pathlib import Path

import numpy as np

from src.models.vggt_utils import configure_device, load_memory_efficient, preprocess_frames
from src.models.vggt_setup import load_vggt_module
from src.tracking.base import Tracker2D
from src.tracking.vggt_windows import DEFAULT_WINDOW_SIZE, validate_window_size


VISIBILITY_RULES = ('vis', 'vis_times_conf')
# Best mean AJ on davis_tuning.txt at DEFAULT_WINDOW_SIZE=20.
DEFAULT_VISIBILITY_RULE = 'vis_times_conf'
DEFAULT_THRESHOLD = 0.1


def validate_visibility_threshold(value):
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Visibility threshold must be finite and in [0, 1].')
    return float(value)


def visibility_mask(vis, conf, rule, threshold=DEFAULT_THRESHOLD):
    """Apply a strict threshold to the raw visibility or the product of both scores."""
    if rule not in VISIBILITY_RULES:
        raise ValueError(f'Unknown VGGT visibility rule {rule!r}; choose from {VISIBILITY_RULES}')
    threshold = validate_visibility_threshold(threshold)
    if rule == 'vis':
        return np.isfinite(vis) & (vis > threshold)
    with np.errstate(invalid='ignore', over='ignore'):
        product = vis * conf
    return np.isfinite(product) & (product > threshold)


class VGGTTracker2D(Tracker2D):
    name = "vggt"

    bidirectional = False
    visibility_threshold = DEFAULT_THRESHOLD

    def __init__(self, device=None, vggt_root=None, checkpoint=None, visibility_rule=DEFAULT_VISIBILITY_RULE,
                 window_size=DEFAULT_WINDOW_SIZE, *, bidirectional=False, visibility_threshold=DEFAULT_THRESHOLD):
        self.bidirectional = bidirectional
        self.visibility_threshold = validate_visibility_threshold(visibility_threshold)
        self.window_size = validate_window_size(window_size)
        if visibility_rule not in VISIBILITY_RULES:
            raise ValueError(f'Unknown VGGT visibility rule {visibility_rule!r}; choose from {VISIBILITY_RULES}')
        self.visibility_rule = visibility_rule
        model_module = load_vggt_module(vggt_root if vggt_root is not None else os.getenv('VGGT_ROOT'))
        self.model_file = Path(model_module.__file__).resolve()

        import torch
        from vggt.utils.load_fn import load_and_preprocess_images

        self.device, self.amp_dtype = configure_device(device)

        if checkpoint is None:
            checkpoint = os.getenv("VGGT_CHECKPOINT")

        if checkpoint is None:
            from huggingface_hub import hf_hub_download
            try:
                checkpoint = hf_hub_download(
                    repo_id="facebook/VGGT-1B",
                    filename="model.safetensors",
                    local_files_only=True,
                )
            except Exception as exc:
                raise FileNotFoundError(
                    "Cached VGGT weights not found. Download facebook/VGGT-1B "
                    "once, or set VGGT_CHECKPOINT to model.safetensors."
                ) from exc

        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"VGGT weights missing at {self.checkpoint}")
        self._model_class = model_module.VGGT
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
            vis = result['vis'][0].float().cpu().numpy()
            conf = result['conf'][0].float().cpu().numpy()
        return tracks, vis, conf

    def _infer_suffix(self, images, query_xy, *, reverse=False):
        """Outputs are in traversal order. Slice in blocks, even when going backwards."""
        order = range(len(images) - 1, -1, -1) if reverse else range(len(images))
        w = self.window_size
        if w is None or len(images) <= w:
            return self._infer(images[list(order)] if reverse else images, query_xy)

        parts = []
        for start in range(1, len(images), w - 1):
            stop = min(start + w - 1, len(images))
            # Index on CPU; only this block is transferred to the GPU by _infer.
            output = self._infer(images[[order[0], *order[start:stop]]], query_xy)
            # Keep the query-frame output once. Never propagate a prediction or
            # overwrite a target with a later block's reference-frame output.
            parts.append(output if start == 1 else tuple(arr[1:] for arr in output))
        return tuple(np.concatenate(chunks, axis=0) for chunks in zip(*parts))

    def track(self, video, queries):
        """Use each point's own reference frame and return original-image pixel tracks."""
        tracks, vis, conf = self.track_raw(video, queries)
        return tracks, visibility_mask(vis, conf, self.visibility_rule, self.visibility_threshold)

    def track_visibility_candidates(self, video, queries):
        """Return identical positions and both candidate masks using one inference per block."""
        tracks, vis, conf = self.track_raw(video, queries)
        return tracks, {r: visibility_mask(vis, conf, r, self.visibility_threshold) for r in VISIBILITY_RULES}

    def track_raw(self, video, queries):
        """Return chronological tracks (T,N,2), raw vis and conf (T,N).

        In forward-only mode pre-query scores are NaN (unobserved). If a query
        has no targets, its known anchor is returned with unit scores. When both
        directions run, only the forward call supplies the shared anchor output.
        """
        images, transform = preprocess_frames(video, self._preprocess)
        source_h, source_w = transform["source_hw"]
        resized_h, resized_w = transform["resized_hw"]
        input_h, input_w = transform["input_hw"]
        scale = np.array([resized_w / source_w, resized_h / source_h])
        offset = np.array([0, transform["crop_top"]])
        queries = np.asarray(queries)
        if queries.ndim != 2 or queries.shape[1] != 3 or not np.isfinite(queries).all():
            raise ValueError('Expected finite (frame, x, y) query rows.')
        times = queries[:, 0].astype(int)
        if np.any((times != queries[:, 0]) | (times < 0) | (times >= len(video))):
            raise ValueError('Query times must be integer indices inside the clip.')
        xy = queries[:, 1:] * scale - offset
        outside = ~((xy >= 0) & (xy < [input_w, input_h])).all(axis=1)
        if np.any(outside):
            ids = np.flatnonzero(outside).tolist()
            raise ValueError(f"VGGT crop excludes query rows {ids}. Choose a window with in-crop queries; none were silently dropped.")

        shape = len(video), len(times)
        tracks = np.zeros((*shape, 2), dtype=np.float32)
        vis = np.full(shape, np.nan, dtype=np.float32)
        conf = np.full_like(vis, np.nan)
        for t in np.unique(times):
            cols = np.flatnonzero(times == t)
            forward = t + 1 < len(video)
            if forward:
                pos, v, c = self._infer_suffix(images[t:], xy[cols])
                tracks[t:, cols] = (pos + offset) / scale
                vis[t:, cols], conf[t:, cols] = v, c
            if self.bidirectional and t > 0:
                pos, v, c = self._infer_suffix(images[:t + 1], xy[cols], reverse=True)
                # Drop the duplicate query frame iff a forward pass supplied it.
                stop = t if forward else t + 1
                tracks[:stop, cols] = (pos[::-1][:stop] + offset) / scale
                vis[:stop, cols], conf[:stop, cols] = v[::-1][:stop], c[::-1][:stop]
            elif not forward:
                tracks[t, cols] = queries[cols, 1:]
                vis[t, cols] = conf[t, cols] = 1.
        return tracks, vis, conf
