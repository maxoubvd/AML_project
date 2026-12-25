"""Export per-point official scores from one saved DAVIS bundle, after motion labeling."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from scripts.pilot_review import load_frames
from scripts.review_davis_gt import DEFAULT_DATA, require_ignored
from src.evaluation.predictions import load_prediction

MIN_VISIBLE_TARGETS = 10
LOW_APD = .25
HIGH_APD = .75
FIELDS = ('sequence', 'clip_id', 'query_mode', 'point_id', 'query_frame', 'scored_targets', 'visible_targets',
          'median_motion_px256', 'AJ', 'APD', 'OA', 'performance')


def point_rows(bundle, video):
    """Use the unchanged scorer separately for each point with visible targets."""
    from src.evaluation.metrics import evaluate_2d

    settings = bundle['settings']
    gt, visible = bundle['gt_tracks'], bundle['gt_visible']
    pred, pred_visible = bundle['pred_tracks'], bundle['pred_visible']
    queries, frames = bundle['queries'], bundle['frame_indices']
    scale = 256 / np.array(video.shape[1:3][::-1])
    for i, point in enumerate(bundle['point_ids']):
        start = int(queries[i, 0])
        mask = visible[start+1:, i]
        n = int(mask.sum())
        performance = 'insufficient'
        if n:
            col = slice(i, i+1)
            sample = dict(video=video, queries=queries[col], gt_tracks=gt[:, col], gt_visible=visible[:, col])
            scores = evaluate_2d(sample, pred[:, col], pred_visible[:, col])
            motion = float(np.median(np.linalg.norm((gt[start+1:, i][mask] - queries[i, 1:]) * scale, axis=1)))
            if n >= MIN_VISIBLE_TARGETS:
                apd = scores['APD']
                performance = 'high' if apd >= HIGH_APD else 'low' if apd <= LOW_APD else 'middle'
        else:
            # No visible target => AJ/APD not used to rate the point; OA still
            # exists if any frames are strictly after the query.
            later = len(video) - start - 1
            oa = float((pred_visible[start+1:, i] == mask).mean()) if later else None
            scores, motion = dict(AJ=None, APD=None, OA=oa), None
        yield dict(sequence=settings['sequence'], clip_id=settings['window_id'],
                   query_mode=settings.get('query_points', ''), point_id=int(point), query_frame=int(frames[start]),
                   scored_targets=len(mask), visible_targets=n, median_motion_px256=motion, performance=performance,
                   **scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction', type=Path, required=True, help='One saved predictions.npz')
    p.add_argument('--data', type=Path, default=DEFAULT_DATA, help='Trusted source DAVIS pickle')
    p.add_argument('--output', type=Path, required=True, help='New score CSV in a Git-ignored path')
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # CPU scoring only
    try:
        output = require_ignored(args.output)
        if output.exists():
            raise FileExistsError(f'Choose a new output file: {output}')
        bundle = load_prediction(args.prediction)
        rgb = load_frames(args.data, bundle)  # verifies source IDs, visible GT and dimensions
        rows = list(point_rows(bundle, rgb))
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} point scores: {output}')


if __name__ == '__main__':
    main()
