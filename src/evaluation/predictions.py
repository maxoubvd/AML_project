"""Portable 2D prediction bundles. Supply the matching clip's RGB to rescore."""
import json
from pathlib import Path

import numpy as np

SAMPLE_KEYS = ('frame_indices', 'point_ids', 'queries', 'gt_tracks', 'gt_visible')


def load_prediction(path):
    with np.load(path, allow_pickle=False) as archive:
        bundle = {k: archive[k] for k in archive.files}
    bundle['settings'] = json.loads(bundle['settings'].item())
    return bundle


def score_prediction(path, *, video, point_ids=None):
    """Optionally select original DAVIS point IDs (not bundle column indices)."""
    from src.evaluation.metrics import evaluate_2d
    b = load_prediction(path)
    if video.shape != (len(b['frame_indices']), *b['image_hw'], 3):
        raise ValueError('RGB frame count or dimensions disagree with the prediction bundle.')
    b['video'] = video
    if point_ids is not None:
        ids = list(point_ids)
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(b['point_ids']):
            raise ValueError('Specify distinct, nonempty original point IDs present in the prediction bundle.')
        keep = np.isin(b['point_ids'], ids)
        b['queries'] = b['queries'][keep]
        for k in ('gt_tracks', 'gt_visible', 'pred_tracks', 'pred_visible'):
            b[k] = b[k][:, keep]
    return evaluate_2d(b, b['pred_tracks'], b['pred_visible'])


def save_prediction(path, clip, tracks, visible, settings):
    """Score in memory, save without overwriting, reload and verify all three metrics."""
    from src.evaluation.metrics import evaluate_2d
    path = Path(path)
    if tracks.shape != clip['gt_tracks'].shape or visible.shape != clip['gt_visible'].shape:
        raise ValueError('Prediction shape does not match the sampled clip.')
    if visible.dtype != np.bool_ or not np.isfinite(tracks).all():
        raise ValueError('Expected boolean visibility and finite predicted pixel positions.')
    scores = evaluate_2d(clip, tracks, visible)
    if not np.isfinite(list(scores.values())).all():
        raise ValueError(f'Cannot verify nonfinite scores: {scores}')
    with path.open('xb') as f:
        np.savez_compressed(f, **{k: clip[k] for k in SAMPLE_KEYS},
                            image_hw=clip['video'].shape[1:3], pred_tracks=tracks, pred_visible=visible,
                            settings=json.dumps(dict(settings, sequence=clip['name'], window_id=clip['window_id']),
                                                sort_keys=True, allow_nan=False))
    reloaded = score_prediction(path, video=clip['video'])
    if scores != reloaded:
        raise RuntimeError(f'{path}: scores changed after reload: {scores} -> {reloaded}')
    return scores
