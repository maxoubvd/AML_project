"""Freeze exact whole-video inputs for a CoTracker3 control against saved VGGT."""
import argparse
from pathlib import Path

import numpy as np

from scripts.review_davis_gt import DEFAULT_DATA, require_ignored
from src.datasets.selection import ARRAYS, load_selection, save_selection
from src.datasets.tapvid import load_tapvid, window_id
from src.evaluation.predictions import SAMPLE_KEYS, load_prediction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA, help='Trusted source DAVIS pickle')
    p.add_argument('--vggt-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Git-ignored selection directory')
    p.add_argument('--sequence', nargs='+', help='Limit to these sequence names for a smoke test')
    args = p.parse_args()
    run = {path.parent.parent.name: path for path in args.vggt_run.glob('*/anchored_w20/predictions.npz')}
    requested = set(args.sequence) if args.sequence else set(run)
    if not requested or not requested <= set(run):
        p.error('Every requested sequence needs a saved anchored_w20 VGGT bundle.')
    seen = set()
    for clip in load_tapvid(args.data, query_points='first-frame'):
        name = clip['name']
        if name not in requested:
            continue
        frames = clip['frame_indices']
        clip['window_id'] = window_id(name, int(frames[0]), int(frames[-1]), 1)
        clip['sampling'] = dict(frame_length=len(frames), actual_frame_length=len(frames), start_frame=0,
                                query_points='first-frame', max_points=None, overlap=0, clips_per_video=1)
        b = load_prediction(run[name]); s = b['settings']
        if ((s['sequence'], s['window_id'], s['query_points']) != (name, clip['window_id'], 'first-frame') or
                not np.array_equal(b['image_hw'], clip['video'].shape[1:3]) or
                any(not np.array_equal(b[k], clip[k], equal_nan=True) for k in SAMPLE_KEYS)):
            raise ValueError(f'{name}: source data and saved VGGT inputs do not match')
        dest = require_ignored(args.output / f'{name}.npz')
        if dest.exists():
            previous = load_selection(dest)
            if (previous['sampling'] != clip['sampling'] or previous['window_id'] != clip['window_id'] or
                    any(not np.array_equal(previous[k], clip[k], equal_nan=True) for k in ARRAYS)):
                raise ValueError(f'{dest}: existing frozen input differs; choose another output directory')
            print(f'Verified {name}', flush=True)
        else:
            save_selection(dest, clip)
            print(f'Froze {name}: {len(frames)} frames, {len(clip["queries"])} queries', flush=True)
        seen.add(name)
    if seen != requested:
        raise ValueError(f'Sequences absent from source DAVIS: {sorted(requested-seen)}')


if __name__ == '__main__':
    main()
