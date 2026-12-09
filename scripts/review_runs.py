"""Read-only inventory of published batch jobs or a flat matched pilot directory."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from scripts.run_vggt import sha256
from src.evaluation.predictions import SAMPLE_KEYS, load_prediction
from src.tracking.comparison import MODES

MODELS = ('vggt', 'cotracker3')
METRICS = ('AJ', 'APD', 'OA')


def _layout(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f'No result directory at {root}')
    if any((root / f'{m}.{ext}').exists() for m in MODELS for ext in ('csv', 'npz')):
        return True, [root.name]
    clips = sorted(d.name for d in root.iterdir() if d.is_dir() and re.fullmatch(r'.+-[0-9a-f]{16}', d.name))
    if not clips:
        raise ValueError('No batch clip directories or flat pilot results here. Choose the batch output root.')
    return False, clips


@dataclass
class Job:
    path: Path
    bundle: dict
    scores: dict


def _read_job(root, flat, clip, tracker, mode):
    folder = root if flat else root / clip / tracker / mode
    pred = folder / (f'{tracker}.npz' if flat else 'predictions.npz')
    csv_path = folder / (f'{tracker}.csv' if flat else 'scores.csv')
    if (flat and not pred.exists() and not csv_path.exists()) or not folder.exists():
        return None
    if not flat:
        receipt = json.loads((folder / 'complete.json').read_text())
        identity = receipt['identity']
        digest = identity['selection_sha256']
        if identity['schema'] != 1 or not re.fullmatch('[a-f0-9]{64}', digest) or not clip.endswith('-' + digest[:16]):
            raise ValueError('Invalid receipt schema or selection digest for folder')
        for path in (pred, csv_path):
            if sha256(path) != receipt['sha256'][path.name]:
                raise ValueError(f'Checksum mismatch: {path.name}')
    b = load_prediction(pred)
    s = b['settings']
    if (s['tracker'], s['mode']) != (tracker, mode):
        raise ValueError('Model/mode does not match the result location')
    if not flat and any(s[k] != identity[k] for k in ('selection_sha256', 'device', 'tracker', 'mode')):
        raise ValueError('Bundle and receipt identify different jobs')
    t, n = len(b['frame_indices']), len(b['point_ids'])
    if (b['queries'].shape != (n, 3) or b['gt_tracks'].shape != (t, n, 2)
            or b['gt_visible'].shape != (t, n) or b['pred_tracks'].shape != (t, n, 2)
            or b['pred_visible'].shape != (t, n) or b['pred_visible'].dtype != np.bool_
            or not t or not n or not np.isfinite(b['pred_tracks']).all()):
        raise ValueError('Invalid tracking arrays for the saved frame/point IDs')
    with csv_path.open(newline='') as f:
        row, = csv.DictReader(f)
    if ((row['window'], row['tracker'], row['mode']) != (s['window_id'], tracker, mode)
            or int(row['frames']) != t or int(row['queries' if flat else 'points']) != n
            or (row.get('reused_from_mode') or None) != s.get('reused_from_mode')):
        raise ValueError('Score row and prediction metadata disagree')
    scores = {k: float(row[k]) for k in METRICS}
    if not all(0 <= v <= 1 for v in scores.values()):
        raise ValueError('Invalid saved metric')
    return Job(pred, b, scores)


def _check_pair(a, b):
    for key in ('sequence', 'window_id', 'query_points', 'selection_sha256'):
        if a['settings'].get(key) != b['settings'].get(key):
            raise ValueError(f'Pair mismatch: {key}')
    for key in (*SAMPLE_KEYS, 'image_hw'):
        if not np.array_equal(a[key], b[key], equal_nan=True):
            raise ValueError(f'Pair mismatch: {key}')


def selected_jobs(run_dir, clip=None, mode='matched'):
    root = Path(run_dir)
    flat, clips = _layout(root)
    if clip is None and len(clips) == 1:
        clip = clips[0]
    if clip not in clips or mode not in MODES or (flat and mode != 'matched'):
        raise ValueError('Select a clip key and available CoTracker3 mode from the inventory.')
    jobs = []
    for tracker, m in zip(MODELS, ('matched', mode)):
        job = _read_job(root, flat, clip, tracker, m)
        if job is None:
            raise ValueError(f'{clip}: missing {tracker}/{m}; no comparison available')
        jobs.append(job)
    _check_pair(*(j.bundle for j in jobs))
    return jobs


def inventory(run_dir):
    """One row per supported job and clip; absent does not imply it was requested."""
    root = Path(run_dir)
    flat, clips = _layout(root)
    rows = []
    for clip in clips:
        staging = not flat and any((root / clip).rglob('.pending-*'))
        reference = None
        for tracker in MODELS:
            for mode in (('matched',) if flat or tracker == 'vggt' else MODES):
                row = dict(clip=clip, tracker=tracker, mode=mode, status='not present',
                           sequence=None, start=None, end=None, points=None, frames=None,
                           AJ=None, APD=None, OA=None, gap_AJ_pp=None, reused_from=None, note='')
                rows.append(row)
                try:
                    job = _read_job(root, flat, clip, tracker, mode)
                    if job is None:
                        if staging:
                            row['note'] = 'Unpublished staging data exists for this clip; not used'
                        continue
                    b, s = job.bundle, job.bundle['settings']
                    row.update(job.scores, status='complete', sequence=s['sequence'], start=int(b['frame_indices'][0]),
                               end=int(b['frame_indices'][-1]), frames=len(b['frame_indices']), points=len(b['point_ids']),
                               reused_from=s.get('reused_from_mode'))
                    if tracker == 'vggt':
                        reference = job
                    elif reference is None:
                        row['note'] = 'No valid VGGT matched result'
                    else:
                        try:
                            _check_pair(reference.bundle, b)
                        except ValueError as exc:
                            row['note'] = str(exc)
                        else:
                            row['gap_AJ_pp'] = 100 * (job.scores['AJ'] - reference.scores['AJ'])
                except FileNotFoundError as exc:
                    row.update(status='incomplete', note=f'Missing {Path(exc.filename).name}')
                except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, zipfile.BadZipFile) as exc:
                    row.update(status='invalid', note=str(exc))
    return rows
