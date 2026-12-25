"""Analyze automatic motion candidates against one saved whole-video VGGT run.

This is the frame-0 diagnostic, not Q6. Never runs a tracker or changes its
predictions. All point and group metrics use the unchanged TAP-Vid scorer.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review_davis_gt import DEFAULT_DATA, ROOT, require_ignored
from scripts.score_davis_points import point_rows
from src.datasets.tapvid import load_tapvid, window_id
from src.evaluation.predictions import SAMPLE_KEYS, load_prediction

KEY = ['sequence', 'clip_id', 'query_mode', 'point_id', 'query_frame']
GROUPS = ('fixed', 'moving', 'uncertain')
METRICS = ('APD', 'AJ', 'OA')
TABLES = ('points', 'groups', 'paired', 'summary', 'frame_groups', 'frame_summary')
CONTROL_TABLES = ('point_comparison', 'group_comparison', 'control_summary', 'frame_comparison')
RUN_FIELDS = ('tracker', 'method', 'window_size', 'query_points', 'bidirectional',
              'checkpoint_sha256', 'model_revision', 'visibility_rule', 'visibility_threshold',
              'device', 'amp_dtype')


def validate_match(labels, bundle, sample):
    """Reject wrong intervals, IDs, queries or source annotations before scoring."""
    s = bundle['settings']
    frames = sample['frame_indices']
    seq = sample['name']
    clip = window_id(seq, int(frames[0]), int(frames[-1]), 1)
    if (s['sequence'], s['window_id'], s['query_points']) != (seq, clip, 'first-frame'):
        raise ValueError(f'{seq}: expected the whole source video and frame-0 queries')
    if not np.array_equal(bundle['image_hw'], sample['video'].shape[1:3]) or any(
            not np.array_equal(bundle[k], sample[k], equal_nan=True) for k in SAMPLE_KEYS):
        raise ValueError(f'{seq}: saved prediction inputs do not match source DAVIS')
    if (bundle['pred_tracks'].shape != sample['gt_tracks'].shape or
            bundle['pred_visible'].shape != sample['gt_visible'].shape or
            bundle['pred_visible'].dtype != np.bool_ or not np.isfinite(bundle['pred_tracks']).all()):
        raise ValueError(f'{seq}: invalid saved prediction arrays')
    expected = dict(sequence=seq, clip_id=clip, query_mode='first-frame', start_frame=int(frames[0]),
                    end_frame=int(frames[-1]), frame_stride=1)
    if any(not labels[k].eq(v).all() for k, v in expected.items()):
        raise ValueError(f'{seq}: label interval or query policy differs from the saved run')
    labels = labels.set_index('point_id', verify_integrity=True)
    ids = bundle['point_ids']
    if set(labels.index) != set(ids) or not np.array_equal(
            labels.loc[ids, 'query_frame'], frames[bundle['queries'][:, 0].astype(int)]):
        raise ValueError(f'{seq}: label point IDs or query frames differ from the saved run')
    return labels.loc[ids].reset_index()


def group_rows(points, bundle, video):
    from src.evaluation.metrics import evaluate_2d

    for motion in ('all', *GROUPS):
        keep = np.ones(len(points), bool) if motion == 'all' else points.point_candidate.eq(motion).to_numpy()
        displacement = points.loc[keep, 'median_motion_px256'].dropna()
        result = dict(sequence=points.sequence.iloc[0], camera_candidate=points.camera_candidate.iloc[0],
                      tuning=bool(points.tuning.iloc[0]), point_candidate=motion,
                      total_points=int(keep.sum()), visible_points=int((keep & points.visible_targets.gt(0)).sum()),
                      visible_targets=int(points.loc[keep, 'visible_targets'].sum()),
                      scored_targets=int(points.loc[keep, 'scored_targets'].sum()),
                      median_point_motion_px256=displacement.median() if len(displacement) else np.nan)
        if result['scored_targets']:
            sample = dict(video=video, queries=bundle['queries'][keep], gt_tracks=bundle['gt_tracks'][:, keep],
                          gt_visible=bundle['gt_visible'][:, keep])
            with np.errstate(divide='ignore', invalid='ignore'):
                result.update(evaluate_2d(sample, bundle['pred_tracks'][:, keep], bundle['pred_visible'][:, keep]))
        else:
            result.update(dict.fromkeys(METRICS, np.nan))
        yield result


def comparisons(groups, *, include_tuning=False):
    paired = groups[groups.point_candidate.isin(('fixed', 'moving'))].pivot(
        index=['sequence', 'camera_candidate', 'tuning'], columns='point_candidate',
        values=['total_points', 'visible_points', 'visible_targets', 'scored_targets', 'median_point_motion_px256', *METRICS])
    paired.columns = [f'{motion}_{field}' for field, motion in paired.columns]
    paired = paired.reset_index()
    # A within-video gap is supplemental; the main summaries include single-group videos.
    paired['paired'] = paired.fixed_APD.notna() & paired.moving_APD.notna()
    for key in METRICS:
        gap = paired[f'fixed_{key}'] - paired[f'moving_{key}']
        paired[f'fixed_minus_moving_{key}_pp'] = 100 * gap.where(paired.paired)

    pool = paired if include_tuning else paired[~paired.tuning]
    summary = []
    for camera in ('all', *GROUPS):
        base = pool if camera == 'all' else pool[pool.camera_candidate.eq(camera)]
        row = dict(camera_candidate=camera, videos=len(base))
        for motion in ('fixed', 'moving'):
            for key in METRICS:
                scores = base[f'{motion}_{key}'].dropna()
                row[f'mean_{motion}_{key}'] = scores.mean()
                row[f'{motion}_{key}_videos'] = len(scores)
        summary.append(row)
    return paired, pd.DataFrame(summary)


def frame_group_rows(points, bundle, video):
    """Use TAP-Vid's formulas for one target at a time, without re-querying VGGT.

    Pack each original frame-0 query and one saved target into a metric batch
    element. The first slot is masked by query-first scoring, so the reductions
    are exactly over that target frame's points. The true lag is kept in the
    output; this changes neither predictions nor visibility decisions.
    """
    from tapnet.tapvid.evaluation_datasets import compute_tapvid_metrics

    frames = bundle['frame_indices']
    if np.any(bundle['queries'][:, 0] != 0):
        raise ValueError('Framewise scoring currently requires frame-0 queries')
    if len(frames) < 2:
        return
    scale = 256 / np.array(video.shape[1:3][::-1])

    def to_pairs(arr):
        # (T,N,...) -> (T-1,N,2,...) with original anchor & target for the scorer.
        return np.stack((np.broadcast_to(arr[:1], arr[1:].shape), arr[1:]), axis=2)

    for motion in ('all', 'fixed', 'moving'):
        keep = np.ones(len(points), bool) if motion == 'all' else points.point_candidate.eq(motion).to_numpy()
        n = int(keep.sum())
        if not n:
            continue
        gt_visible = bundle['gt_visible'][:, keep]
        pred_visible = bundle['pred_visible'][:, keep]
        q = bundle['queries'][keep].copy()
        q[:, 1:] *= scale
        q = np.broadcast_to(q[:, [0, 2, 1]], (len(frames) - 1, n, 3))
        with np.errstate(divide='ignore', invalid='ignore'):
            metrics = compute_tapvid_metrics(q, ~to_pairs(gt_visible),
                                             to_pairs(bundle['gt_tracks'][:, keep] * scale),
                                             ~to_pairs(pred_visible),
                                             to_pairs(bundle['pred_tracks'][:, keep] * scale), query_mode='first')
        for i, t in enumerate(frames[1:]):
            yield dict(sequence=points.sequence.iloc[0], camera_candidate=points.camera_candidate.iloc[0],
                       tuning=bool(points.tuning.iloc[0]), point_candidate=motion, source_frame=int(t),
                       frames_since_query=int(t - frames[0]), scored_targets=n,
                       visible_targets=int(gt_visible[i + 1].sum()), APD=float(metrics['average_pts_within_thresh'][i]),
                       AJ=float(metrics['average_jaccard'][i]))


def frame_summary(frame_groups, *, include_tuning=False):
    pool = frame_groups if include_tuning else frame_groups.loc[~frame_groups.tuning]
    for lag, frame in pool.groupby('frames_since_query'):
        for metric in ('APD', 'AJ'):
            stats = dict(frames_since_query=lag, metric=metric)
            for motion in ('all', 'fixed', 'moving'):
                scores = frame.loc[frame.point_candidate.eq(motion), metric].dropna()
                stats[f'{motion}_mean'] = scores.mean()
                stats[f'{motion}_videos'] = len(scores)
            yield stats


def index_controls(control_run, sequences):
    paths = {}
    for path in control_run.glob('*/cotracker3/standard-offline/predictions.npz'):
        if not (path.parent / 'complete.json').is_file():
            raise ValueError(f'No completed batch receipt for {path}')
        name = load_prediction(path)['settings']['sequence']
        if name in paths:
            raise ValueError(f'Multiple CoTracker3 bundles for {name}')
        paths[name] = path
    if set(paths) != set(sequences):
        raise ValueError(f'CoTracker3 coverage mismatch: missing {sorted(set(sequences)-set(paths))}, '
                         f'unexpected {sorted(set(paths)-set(sequences))}')
    return paths


def compare_scores(vggt, control, keys, metrics):
    """Keep VGGT context, check exact join coverage, and add paired deltas."""
    v = vggt.rename(columns={key: f'vggt_{key}' for key in metrics})
    c = control[[*keys, *metrics, 'control_device']].rename(columns={key: f'cotracker3_{key}' for key in metrics})
    match = v.merge(c, on=keys, how='outer', validate='one_to_one', indicator=True)
    if not match['_merge'].eq('both').all():
        raise ValueError('VGGT and CoTracker3 score rows have different keys')
    for key in metrics:
        match[f'gap_{key}_pp'] = 100 * (match[f'cotracker3_{key}'] - match[f'vggt_{key}'])
    return match.drop(columns='_merge')


def tracker_means(comparison, *, include_tuning=False, framewise=False):
    """Equal video weights on the same sequences for both trackers per metric."""
    pool = comparison if include_tuning else comparison.loc[~comparison.tuning]
    keys = ['point_candidate', 'frames_since_query'] if framewise else ['point_candidate']
    metrics = ('APD', 'AJ') if framewise else METRICS
    for group, part in pool.groupby(keys):
        meta = dict(zip(keys, group if isinstance(group, tuple) else (group,)))
        for metric in metrics:
            cols = [f'vggt_{metric}', f'cotracker3_{metric}']
            valid = part.dropna(subset=cols)
            if valid.sequence.duplicated().any():
                raise ValueError('A video contributes more than once to a comparison group')
            yield dict(**meta, metric=metric, videos=len(valid), vggt_mean=valid[cols[0]].mean(),
                       cotracker3_mean=valid[cols[1]].mean(), gap_pp=valid[f'gap_{metric}_pp'].mean())


def analyze(data, labels_path, run, tuning_subset, *, include_tuning=False, control_run=None):
    labels = pd.read_csv(labels_path, keep_default_na=False)
    for field in ('point_candidate', 'camera_candidate'):
        if not labels[field].isin(GROUPS).all():
            raise ValueError(f'Invalid automatic labels in {field}')
    if labels['method'].nunique() != 1 or labels.duplicated(KEY).any():
        raise ValueError('Expected a single labeling method and unique point keys')
    by_sequence = dict(tuple(labels.groupby('sequence', sort=False)))
    paths = {p.parent.parent.name: p for p in run.glob('*/anchored_w20/predictions.npz')}
    if not paths or set(paths) != set(by_sequence):
        raise ValueError(f'Label and prediction sequences differ: missing labels {sorted(set(paths)-set(by_sequence))}; '
                         f'missing predictions {sorted(set(by_sequence)-set(paths))}')
    tuning = set(tuning_subset.read_text().split())
    if not tuning or not tuning <= set(paths):
        raise ValueError('Tuning subset missing from the saved whole-DAVIS run')
    controls = index_controls(control_run, paths) if control_run is not None else {}
    points, groups, frames, identity, seen = [], [], [], None, set()
    control_points, control_groups, control_frames, control_identity = [], [], [], None
    for sample in load_tapvid(data, query_points='first-frame'):
        seq = sample['name']
        if seq not in paths:
            raise ValueError(f'Missing labels and predictions for DAVIS sequence {seq}')
        bundle = load_prediction(paths[seq])
        label = validate_match(by_sequence[seq], bundle, sample)
        if label.camera_candidate.nunique() != 1:
            raise ValueError(f'{seq}: expected one camera-motion candidate for the video')
        settings = bundle['settings']
        if tuple(settings[k] for k in RUN_FIELDS[:5]) != ('vggt', 'anchored', 20, 'first-frame', False):
            raise ValueError(f'{seq}: expected the fixed-anchor, forward w=20 diagnostic')
        new_id = tuple(settings[k] for k in RUN_FIELDS)
        if identity is not None and new_id != identity:
            raise ValueError(f'{seq}: inconsistent inference settings across the saved run')
        identity = new_id
        seen.add(seq)
        video = sample['video']
        score = pd.DataFrame(point_rows(bundle, video))
        joined = score.merge(label, on=KEY, how='left', validate='one_to_one', indicator=True)
        if not joined['_merge'].eq('both').all() or len(joined) != len(label):
            raise ValueError(f'{seq}: incomplete point join')
        joined = joined.drop(columns='_merge')
        joined['tuning'] = seq in tuning
        gt, pred = bundle['gt_visible'], bundle['pred_visible']
        eligible = np.arange(len(video))[:, None] > bundle['queries'][None, :, 0]
        joined['false_visible_targets'] = np.sum(eligible & ~gt & pred, axis=0)
        joined['missed_visible_targets'] = np.sum(eligible & gt & ~pred, axis=0)
        points.append(joined)
        groups.extend(group_rows(joined, bundle, video))
        frames.extend(frame_group_rows(joined, bundle, video))
        if controls:
            control = load_prediction(controls[seq])
            validate_match(by_sequence[seq], control, sample)
            s = control['settings']
            if (s['tracker'], s['mode']) != ('cotracker3', 'standard-offline'):
                raise ValueError(f'{seq}: expected the offline CoTracker3 control')
            c_id = tuple(s[k] for k in ('checkpoint_sha256', 'model_revision', 'precision', 'visibility_rule'))
            if control_identity is not None and c_id != control_identity:
                raise ValueError(f'{seq}: inconsistent settings in CoTracker3 control')
            control_identity = c_id
            control_points.extend(dict(r, control_device=s['device']) for r in point_rows(control, video))
            control_groups.extend(dict(r, control_device=s['device']) for r in group_rows(joined, control, video))
            control_frames.extend(dict(r, control_device=s['device']) for r in frame_group_rows(joined, control, video))
    if seen != set(paths):
        raise ValueError(f'Run contains sequences absent from the source: {sorted(set(paths)-seen)}')
    groups = pd.DataFrame(groups)
    paired, summary = comparisons(groups, include_tuning=include_tuning)
    frames = pd.DataFrame(frames)
    tables = {'points': pd.concat(points, ignore_index=True), 'groups': groups, 'paired': paired, 'summary': summary,
              'frame_groups': frames, 'frame_summary': pd.DataFrame(frame_summary(frames, include_tuning=include_tuning))}
    if controls:
        group_keys = ['sequence', 'point_candidate']
        group_compare = compare_scores(groups, pd.DataFrame(control_groups), group_keys, METRICS)
        frame_compare = compare_scores(frames, pd.DataFrame(control_frames), [*group_keys, 'frames_since_query'], ('APD', 'AJ'))
        tables.update(point_comparison=compare_scores(tables['points'], pd.DataFrame(control_points), KEY, METRICS),
                      group_comparison=group_compare,
                      control_summary=pd.DataFrame(tracker_means(group_compare, include_tuning=include_tuning)),
                      frame_comparison=pd.DataFrame(tracker_means(frame_compare, include_tuning=include_tuning, framewise=True)))
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA, help='Trusted source DAVIS pickle')
    p.add_argument('--labels', type=Path, required=True, help='Combined automatic motion-suggestions CSV')
    p.add_argument('--run', type=Path, required=True, help='Whole-video VGGT run directory')
    p.add_argument('--control-run', type=Path, help='Optional complete CoTracker3 standard-offline batch directory')
    p.add_argument('--tuning-subset', type=Path, default=ROOT / 'configs/subsets/davis_tuning.txt')
    p.add_argument('--include-tuning', action='store_true', help='Include tuning videos in descriptive summaries')
    p.add_argument('--output', type=Path, required=True, help='New Git-ignored output directory')
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    try:
        output = require_ignored(args.output / 'points.csv').parent
        if output.exists():
            raise FileExistsError(f'Choose a new output directory: {output}')
        names = TABLES + CONTROL_TABLES if args.control_run is not None else TABLES
        for name in names[1:]:
            require_ignored(output / f'{name}.csv')
        tables = analyze(args.data, args.labels, args.run, args.tuning_subset, include_tuning=args.include_tuning,
                         control_run=args.control_run)
        output.mkdir(parents=True, exist_ok=False)
        for name, table in tables.items():
            table.to_csv(output / f'{name}.csv', index=False, mode='x')
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))
    print(f'Analyzed {len(tables["points"])} points in {len(tables["paired"])} videos: {output}')


if __name__ == '__main__':
    main()
