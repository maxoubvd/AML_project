"""Freeze one sample_davis result, not a recipe to sample the archive again."""
import json
from pathlib import Path

import numpy as np

from src.datasets.tapvid import QUERY_POINT_MODES, window_id


ARRAYS = ('video', 'queries', 'frame_indices', 'point_ids', 'gt_tracks', 'gt_visible')
META = ('name', 'window_id', 'sampling', 'eligible_point_count')


def _validate(clip):
    rgb, q, frames, ids, gt, vis = (clip[k] for k in ARRAYS)
    t, n = len(frames), len(ids)
    if (t < 2 or not n or frames.shape != (t,) or ids.shape != (n,)
            or frames.dtype.kind not in 'iu' or ids.dtype.kind not in 'iu'
            or np.any(frames < 0) or not np.all(np.diff(frames) == 1)
            or np.any(ids < 0) or len(set(ids)) != n):
        raise ValueError('Expected consecutive original frame IDs and distinct original point IDs.')
    if rgb.ndim != 4 or rgb.shape[0] != t or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Invalid RGB video in selection.')
    if q.shape != (n, 3) or gt.shape != (t, n, 2) or vis.shape != (t, n) or vis.dtype != np.bool_:
        raise ValueError('Query and annotation shapes must agree with the source IDs.')
    first = vis.argmax(axis=0)
    if (not vis.any(0).all() or not np.isfinite(q).all() or not np.array_equal(q[:, 0], first)
            or not np.array_equal(q[:, 1:], gt[first, np.arange(n)])):
        raise ValueError('Queries must match the first visible GT observation for each selected point.')
    settings = clip['sampling']
    if (clip['window_id'] != window_id(clip['name'], frames[0], frames[-1], 1)
            or settings.get('actual_frame_length', settings['frame_length']) != t
            or t > settings['frame_length']
            or (settings.get('clips_per_video') is not None and settings['frame_length'] != t)
            or settings['query_points'] not in QUERY_POINT_MODES
            or (settings['query_points'] == 'first-frame' and first.any())):
        raise ValueError('Window/policy metadata does not match the saved arrays.')
    eligible, cap = clip['eligible_point_count'], settings['max_points']
    if n != (eligible if cap is None else min(eligible, cap)):
        raise ValueError('Selected point count does not match the sampling cap.')


def save_selection(path, clip):
    """Notebook handoff: save exact pixels and annotations, refusing to overwrite."""
    _validate(clip)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({k: clip[k] for k in META}, allow_nan=False)
    with path.open('xb') as f:
        np.savez_compressed(f, metadata=metadata, **{k: clip[k] for k in ARRAYS})
    return path


def load_selection(path):
    with np.load(path, allow_pickle=False) as archive:
        clip = json.loads(archive['metadata'].item())
        clip.update({k: archive[k] for k in ARRAYS})
    _validate(clip)
    return clip
