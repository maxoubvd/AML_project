"""Plan DAVIS comparison passes without importing trackers, weights, or metrics."""
from dataclasses import dataclass

import numpy as np


MODES = ('matched', 'standard-offline', 'suffix-all', 'whole-group')


@dataclass
class _Pass:
    start: int          # input video = sampled video[start:]
    inputs: np.ndarray  # query columns supplied to the model
    targets: np.ndarray # columns to keep for scoring (subset of inputs)


def _plan(frame_count, queries, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown mode {mode!r}; choose from {MODES}.')
    queries = np.asarray(queries)
    if queries.ndim != 2 or queries.shape[1] != 3 or not np.isfinite(queries).all():
        raise ValueError('Expected finite (frame, x, y) queries of shape (N, 3).')
    times = queries[:, 0]
    if np.any((times < 0) | (times >= frame_count) | (times != np.floor(times))):
        raise ValueError('Query times must be integer indices inside the clip.')
    times = times.astype(int)
    # Last-frame queries have no scored frames, but can still be support inputs.
    scored = np.flatnonzero(times < frame_count - 1)
    if mode == 'standard-offline':
        return times, ([_Pass(0, np.arange(len(times)), scored)] if len(scored) else [])
    passes = []
    for t in np.unique(times[scored]):
        target = np.flatnonzero(times == t)
        inputs = np.flatnonzero(times >= t) if mode == 'suffix-all' else target
        passes.append(_Pass(0 if mode == 'whole-group' else t, inputs, target))
    return times, passes


def pass_signature(clip, mode):
    """For one fixed clip/tracker: equal iff calls and retained columns are identical."""
    _, passes = _plan(len(clip['video']), clip['queries'], mode)
    return tuple((int(p.start), tuple(p.inputs.tolist()), tuple(p.targets.tolist())) for p in passes)


def describe_passes(clip, mode='matched'):
    """Notebook dry run: rows use original DAVIS IDs; no models or files involved.

    One row per scored query group. Rows sharing a pass number describe ONE
    forward call. Input query times are relative to that pass's first frame.
    The matched plan applies to both models; other modes are CoTracker3 only.
    """
    frames, points = np.asarray(clip['frame_indices']), np.asarray(clip['point_ids'])
    times, passes = _plan(len(clip['video']), clip['queries'], mode)
    if frames.shape != (len(clip['video']),) or points.shape != times.shape:
        raise ValueError('Original frame and point IDs must match the sampled clip.')
    rows = []
    for number, p in enumerate(passes, 1):
        for t in np.unique(times[p.targets]):
            target = p.targets[times[p.targets] == t]
            rows.append(dict(mode=mode, pass_number=number,
                             input_frame_ids=frames[p.start:].tolist(),
                             input_point_ids=points[p.inputs].tolist(),
                             input_query_times=(times[p.inputs] - p.start).tolist(),
                             scored_frame_ids=frames[t + 1:].tolist(),
                             scored_point_ids=points[target].tolist()))
    return rows


def run_passes(frame_count, queries, track_pass, mode='matched'):
    """Execute a plan, keeping only target outputs in the original (T,N) order.

    track_pass(start, local_queries) supplies the chosen model with video[start:]
    and local (t,x,y) queries. Pre-query values are not used in TAP-Vid scoring.
    """
    queries = np.asarray(queries)
    times, passes = _plan(frame_count, queries, mode)
    tracks = np.zeros((frame_count, len(times), 2), dtype=np.float32)
    visible = np.zeros((frame_count, len(times)), dtype=bool)
    tracks[times, np.arange(len(times))] = queries[:, 1:]
    visible[times, np.arange(len(times))] = True
    for p in passes:
        local = queries[p.inputs].copy()
        local[:, 0] -= p.start
        positions, flags = track_pass(p.start, local)
        shape = (frame_count - p.start, len(p.inputs))
        if positions.shape != (*shape, 2) or flags.shape != shape or flags.dtype != np.bool_:
            raise ValueError(f'Invalid tracker outputs for {mode} pass starting at {p.start}.')
        # inputs and targets are sorted original column indices. Discard supports.
        cols = np.searchsorted(p.inputs, p.targets)
        tracks[p.start:, p.targets] = positions[:, cols]
        visible[p.start:, p.targets] = flags[:, cols]
    return tracks, visible


def track_query_suffixes(frame_count, queries, track_suffix):
    """Give queries starting at t only frames t onward; scatter results into clip order.

    ``track_suffix(start, local_queries)`` receives (t, x, y) queries with t=0.
    TAP-Vid ignores the query frame and all earlier frames, so a query on the
    last frame needs no model pass and pre-query entries are placeholders.
    """
    return run_passes(frame_count, queries, track_suffix, mode='matched')


def track_cotracker_clip(tracker, clip, mode='matched'):
    """Run one selected CoTracker3 mode on a notebook or shared-loader sample."""
    video = clip['video']
    return run_passes(len(video), clip['queries'],
                      lambda start, local: tracker.track(video[start:], local), mode)
