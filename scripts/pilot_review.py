"""Review paired Step 3 prediction bundles. No inference and no file writes."""
import argparse
import base64
import html
import io
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from scripts.review_runs import MODELS, selected_jobs
from src.evaluation.predictions import score_prediction


def load_frames(path, bundle):
    """The trusted DAVIS pickle is monolithic. Retain only the exact sampled RGBs."""
    with Path(path).open('rb') as f:
        source = pickle.load(f)[bundle['settings']['sequence']]
    frames, points = bundle['frame_indices'], bundle['point_ids']
    t, h, w, _ = source['video'].shape
    if not (np.all((0 <= frames) & (frames < t)) and np.all(np.diff(frames) > 0)
            and np.all((0 <= points) & (points < len(source['points'])))
            and np.array_equal([h, w], bundle['image_hw'])):
        raise ValueError('Saved IDs or image dimensions do not match this DAVIS sequence.')
    vis = ~source['occluded'][np.ix_(points, frames)].T
    xy = source['points'][np.ix_(points, frames)].transpose(1, 0, 2) * [w, h]
    if not np.array_equal(vis, bundle['gt_visible']) or not np.allclose(xy[vis], bundle['gt_tracks'][vis]):
        raise ValueError('The selected DAVIS source does not match the saved point annotations.')
    return source['video'][frames]


def player_html(run_dir, dataset, *, clip=None, mode='matched'):
    a, b = (j.bundle for j in selected_jobs(run_dir, clip, mode))
    rgb = load_frames(dataset, a)
    images = []
    for frame in rgb:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format='PNG')
        images.append('data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'))
    # Occluded GT positions are not observations (and may be non-finite).
    gt = np.where(a['gt_visible'][..., None], a['gt_tracks'], 0.)
    data = dict(images=images, frames=a['frame_indices'].tolist(), ids=a['point_ids'].tolist(),
                times=a['queries'][:, 0].astype(int).tolist(), hw=a['image_hw'].tolist(),
                xy=[arr.tolist() for arr in (gt, a['pred_tracks'], b['pred_tracks'])],
                vis=[arr.tolist() for arr in (a['gt_visible'], a['pred_visible'], b['pred_visible'])])
    template = Path(__file__).with_name('pilot_player.html').read_text(encoding='utf-8')
    doc = template.replace('/*__PAYLOAD__*/', json.dumps(data, separators=(',', ':'), allow_nan=False))
    return ('<iframe title="Paired DAVIS track review" sandbox="allow-scripts" '
            'style="width:100%;height:680px;border:0" srcdoc="' + html.escape(doc, quote=True) + '"></iframe>')


def main():
    p = argparse.ArgumentParser(description='Recompute paired metrics on CPU using the shared evaluator.')
    p.add_argument('run_dir', type=Path)
    p.add_argument('--clip', help='Batch inventory clip key')
    p.add_argument('--mode', default='matched', help='CoTracker3 mode to compare to VGGT matched')
    p.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] /
                   'data/tapvid_davis/tapvid_davis/tapvid_davis.pkl', help='Trusted source DAVIS pickle')
    args = p.parse_args()
    jobs = selected_jobs(args.run_dir, args.clip, args.mode)
    rgb = load_frames(args.data, jobs[0].bundle)  # paired jobs already have identical frame IDs and GT
    scores = {}
    for name, job in zip(MODELS, jobs):
        scores[name] = score_prediction(job.path, video=rgb)
        if scores[name] != job.scores:
            raise ValueError(f'{job.path}: official scores do not reproduce the saved CSV')
    print(json.dumps(scores, allow_nan=False))


if __name__ == '__main__':
    main()
