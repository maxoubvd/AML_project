"""Export an offline, prediction-free RGB and ground-truth reviewer for one DAVIS clip."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import pickle
import subprocess

import numpy as np
from PIL import Image

from src.datasets.selection import load_selection
from src.datasets.tapvid import QUERY_POINT_MODES, sample_davis

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/tapvid_davis/tapvid_davis/tapvid_davis.pkl'


def load_clip(data, sequence, start=0, length=None, query_points='first-visible'):
    """Use the shared sampling implementation and the original source frame/point IDs."""
    with Path(data).open('rb') as f:
        source = pickle.load(f)[sequence]  # trusted benchmark archive only
    frame_length = len(source['video']) - start if length is None else length
    clip, = sample_davis({sequence: source}, video_names=sequence, clips_per_video=1,
                         start_frame=start, frame_length=frame_length, query_points=query_points)
    return clip


def render_html(clip, *, suggestions=None):
    rgb = clip['video']
    frames, points = clip['frame_indices'], clip['point_ids']
    tracks, visible = clip['gt_tracks'], clip['gt_visible']
    if not np.isfinite(tracks[visible]).all():
        raise ValueError('A GT-visible point has no finite coordinates.')
    # Occluded coordinates may be placeholders: do not expose them in the reviewer.
    xy = [[pos.tolist() if observed else None for pos, observed in zip(row, mask)]
          for row, mask in zip(tracks, visible)]
    data = dict(sequence=clip['name'], clipId=clip['window_id'],
                queryMode=clip['sampling']['query_points'], frames=frames.tolist(),
                pointIds=points.tolist(), queryFrames=frames[clip['queries'][:, 0].astype(int)].tolist(),
                hw=list(rgb.shape[1:3]), xy=xy)
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode())
    digest.update(memoryview(np.ascontiguousarray(rgb)).cast('B'))
    data['storageKey'] = 'davis-gt-review-v1:' + digest.hexdigest()
    if suggestions is not None:
        data['suggestions'] = suggestions
    data['images'] = []
    for frame in rgb:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format='PNG')
        data['images'].append('data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'))
    template = Path(__file__).with_name('davis_gt_reviewer.html').read_text(encoding='utf-8')
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return template.replace('/*__PAYLOAD__*/', payload)


def require_ignored(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Write outputs to a Git-ignored path inside the project, e.g. results/gt-review/.')
    result = subprocess.run(['git', 'check-ignore', '-q', '--', str(path.relative_to(ROOT))], cwd=ROOT)
    if result.returncode:
        raise ValueError(f'Generated outputs must be Git-ignored: {path}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--sequence', help='Original DAVIS video name')
    source.add_argument('--selection', type=Path, help='A frozen RGB/GT selection, not a prediction bundle')
    parser.add_argument('--data', type=Path, help=f'Trusted DAVIS pickle (default: {DEFAULT_DATA.relative_to(ROOT)})')
    parser.add_argument('--start', type=int, help='Zero-based inclusive source frame (default: 0)')
    parser.add_argument('--length', type=int, help='Number of frames (default: through the end)')
    parser.add_argument('--query-points', choices=QUERY_POINT_MODES, help='Default: first-visible in this interval')
    parser.add_argument('--suggest-motion', action='store_true', help='Estimate motion candidates from RGB/GT and also write a CSV')
    parser.add_argument('--output', type=Path, required=True, help='New Git-ignored HTML path')
    args = parser.parse_args()
    if args.selection and any(x is not None for x in (args.data, args.start, args.length, args.query_points)):
        parser.error('--selection already fixes data, frames and queries')
    try:
        output = require_ignored(args.output)
        if output.exists():
            raise FileExistsError(f'Choose a new output file: {output}')
        csv_path = (require_ignored(output.with_name(output.stem + '-motion-suggestions.csv'))
                    if args.suggest_motion else None)
        if csv_path is not None and csv_path.exists():
            raise FileExistsError(f'Choose a new output file: {csv_path}')
        clip = (load_selection(args.selection) if args.selection else
                load_clip(args.data or DEFAULT_DATA, args.sequence, args.start or 0, args.length,
                          args.query_points or 'first-visible'))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    output.parent.mkdir(parents=True, exist_ok=True)
    suggestions = None
    if csv_path is not None:
        from collections import Counter
        from src.datasets.davis_motion import suggest_motion
        from src.datasets.davis_motion_csv import candidate_rows, write_candidate_csv

        suggestions = suggest_motion(clip)
        frames = clip['frame_indices']
        rows = list(candidate_rows(sequence=clip['name'], clip_id=clip['window_id'],
                                   query_mode=clip['sampling']['query_points'], frames=frames,
                                   point_ids=clip['point_ids'], query_frames=frames[clip['queries'][:, 0].astype(int)],
                                   report=suggestions))
        counts = Counter(p['candidate'] for p in suggestions['points'])
        print(f'Auto camera: {suggestions["camera"]}; ' + ', '.join(f'{k}: {counts[k]}' for k in ('fixed', 'moving', 'uncertain')))
    page = render_html(clip, suggestions=suggestions)
    with output.open('x', encoding='utf-8') as f:
        f.write(page)
    if csv_path is not None:
        write_candidate_csv(csv_path, rows)
        print(f'Automatic candidates CSV: {csv_path}')
    print(f'{clip["window_id"]}: {len(clip["video"])} RGB frames, {len(clip["point_ids"])} GT track IDs')
    print(f'Open {output} in a browser. No predictions loaded.')


if __name__ == '__main__':
    main()
