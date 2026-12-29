"""Resumable Open-D4RT inference on videos longer than the model clip.

Open-D4RT's ``_infer_tracks`` (``infer_track_3d.py``) covers a long video with
one clip per (target frame, query frame) pair: the query frame plus the frames
just before the target. It keeps everything in memory, so an interruption after
several hours loses the whole sequence. ``infer_long_video`` runs the same clips
through the same Open-D4RT functions, and saves the partial result every
``save_every`` clips. A finished result stays on disk and is reused as is.

The only difference in the computation: ``_infer_tracks`` also decodes every
query in the coordinates of frame 0 (``tracks_xyz_ref0``). Our trackers do not
use that output and it does not affect the others, so it is skipped.
"""
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

FIELDS = {"tracks_xyz_local": "xyz_3d", "tracks_uv_norm": "uv_2d", "tracks_visibility_logits": "visibility"}


def clip_groups(impl, num_frames, clip_frames, query_sources):
    """Map each distinct clip to its (target frame, query frame) pairs, in Open-D4RT's order."""
    groups = {}
    for target in range(num_frames):
        for source in sorted({int(s) for s in query_sources}):
            clip = impl._make_anchor_clip_indices(
                num_frames=num_frames, clip_frames=clip_frames, target_idx=target, source_idx=source)
            groups.setdefault(tuple(int(i) for i in clip), []).append((target, source))
    return groups


def run_signature(model_id, clip_frames, chunk_size, aspect_ratio, *arrays):
    """Hash of everything the result depends on: model, settings, video and queries."""
    digest = hashlib.sha256(repr((model_id, clip_frames, chunk_size, float(aspect_ratio))).encode())
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(repr((array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _save(path, state, done, signature):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    with temporary.open("wb") as file:
        np.savez(file, done=done, signature=signature, **state)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def infer_long_video(impl, model, video, aspect_ratio, query_uv, query_sources, chunk_size,
                     model_id, cache_dir, save_every=200):
    """Track ``query_uv`` (N, 2), normalised to [0, 1], in ``video`` (T, H, W, 3).

    Call it inside the autocast context used for the model. Returns the
    ``tracks_*`` arrays of ``_infer_tracks`` that our trackers read.
    """
    num_frames, num_queries = len(video), len(query_uv)
    clip_frames = impl._model_clip_frames(model)
    device = next(model.parameters()).device
    sources = np.asarray(query_sources, dtype=np.int64)
    groups = list(clip_groups(impl, num_frames, clip_frames, sources).items())

    state = {
        "tracks_xyz_local": np.full((num_queries, num_frames, 3), np.nan, np.float32),
        "tracks_uv_norm": np.full((num_queries, num_frames, 2), np.nan, np.float32),
        "tracks_visibility_logits": np.full((num_queries, num_frames), np.nan, np.float32),
    }
    done = 0
    signature = run_signature(model_id, clip_frames, chunk_size, aspect_ratio, video, query_uv, sources)
    path = Path(cache_dir) / f"{signature[:16]}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature:
                raise ValueError(f"{path} belongs to another run")
            done = int(saved["done"])
            state = {name: saved[name] for name in FIELDS}
    print(f"D4RT: {done}/{len(groups)} clips already in {path}", flush=True)

    if done < len(groups):
        frames = torch.from_numpy(video).to(device=device, dtype=torch.float32)
        frames = frames.permute(0, 3, 1, 2).unsqueeze(0) / 255.0
        aspect = torch.tensor([[aspect_ratio]], device=device, dtype=torch.float32)
        started, first = time.monotonic(), done
        for index in range(done, len(groups)):
            clip, pairs = groups[index]
            with torch.no_grad():
                _run_clip(impl, model, frames, aspect, query_uv, sources, chunk_size, clip, pairs, state)
            count = index + 1
            if count % save_every == 0 or count == len(groups):
                _save(path, state, count, signature)
                speed = (time.monotonic() - started) / (count - first)
                print(f"D4RT: {count}/{len(groups)} clips, {speed:.2f} s/clip, "
                      f"{speed * (len(groups) - count) / 3600:.1f} h left", flush=True)

    # Same threshold as Open-D4RT.
    visible = 1.0 / (1.0 + np.exp(-state["tracks_visibility_logits"])) > 0.5
    return {**state, "tracks_visibility": visible}


def _run_clip(impl, model, frames, aspect, query_uv, sources, chunk_size, clip, pairs, state):
    video_clip = frames[:, np.asarray(clip, dtype=np.int64)]
    memory = impl._encode_model_memory(model=model, video_b=video_clip, aspect_b=aspect)
    # First occurrence, as in Open-D4RT: the clip of target 0 holds frame 0 twice.
    position = {frame: clip.index(frame) for frame in clip}
    targets_by_source = {}
    for target, source in pairs:
        targets_by_source.setdefault(source, []).append(target)

    for source, targets in targets_by_source.items():
        points = np.flatnonzero(sources == source)
        targets = np.asarray(targets, dtype=np.int64)
        local_targets = np.asarray([position[t] for t in targets], dtype=np.int64)
        repeated = np.tile(local_targets, len(points))
        query = impl._build_query_for_targets(
            query_uv_norm=np.repeat(query_uv[points], len(targets), axis=0),
            t_src=np.full(len(repeated), position[source], dtype=np.int64),
            t_tgt=repeated,
            t_cam=repeated.copy(),  # 3D output in the camera of the target frame
            device=frames.device,
        )
        output = impl._run_model_for_queries(
            model=model, video_b=video_clip, aspect_b=aspect, query=query,
            chunk_size=chunk_size, memory_b=memory)
        for name, key in FIELDS.items():
            values = output[key].numpy()
            state[name][points[:, None], targets[None, :]] = values.reshape(
                len(points), len(targets), *values.shape[1:]).astype(np.float32)
