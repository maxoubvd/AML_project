"""Render the three reviewed VGGT Q2 failures from saved whole-video predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.review_davis_gt import require_ignored
from src.datasets.selection import load_selection
from src.evaluation.metrics import evaluate_2d
from src.evaluation.predictions import SAMPLE_KEYS, load_prediction

# Display a few frames, but score the named point(s) on the entire video.
EXAMPLES = (
    ('car-shadow', 'A moving car and a fixed landmark in the same scene',
     ((0, 'query'), (4, 'VGGT drifts away from the car'), (19, 'Car point marked occluded'), (30, 'Post still tracked')),
     ((0, 'car body'), (14, 'roadside post'))),
    ('dance-twirl', 'VGGT loses a point on the dancer',
     ((0, 'query'), (3, 'Visible prediction drifts'), (7, 'GT visible, VGGT occluded'), (20, 'Error persists after block change')),
     ((8, 'dancer'),)),
    ('breakdance', 'VGGT reports visibility through an annotated occlusion',
     ((0, 'query'), (19, 'Visible point located accurately'), (27, 'GT occluded, VGGT visible'), (42, 'False visibility persists')),
     ((14, 'background spectator area'),)),
)
METRICS = ('AJ', 'APD', 'OA')


def load_inputs(sequence, selections, vggt_run, control_run):
    clip = load_selection(selections / f'{sequence}.npz')
    a = vggt_run / sequence / 'anchored_w20' / 'predictions.npz'
    candidates = sorted(control_run.glob(f'{sequence}-*/cotracker3/standard-offline/predictions.npz'))
    if len(candidates) != 1 or not (candidates[0].parent / 'complete.json').is_file():
        raise ValueError(f'{sequence}: expected exactly one completed CoTracker3 bundle')
    runs = {'VGGT': load_prediction(a), 'CoTracker3': load_prediction(candidates[0])}
    for name, run in runs.items():
        settings = run['settings']
        if ((settings['sequence'], settings['window_id'], settings['query_points']) !=
                (sequence, clip['window_id'], 'first-frame') or
                not np.array_equal(run['image_hw'], clip['video'].shape[1:3]) or
                any(not np.array_equal(run[k], clip[k], equal_nan=True) for k in SAMPLE_KEYS)):
            raise ValueError(f'{sequence}: {name} pred bundle disagrees with frozen input')
    return clip, runs


def score_points(clip, runs, points):
    for point, role in points:
        col = np.flatnonzero(clip['point_ids'] == point)
        if len(col) != 1:
            raise ValueError(f'{clip["name"]}: original point {point} is missing or repeated')
        i = col[0]
        start = int(clip['queries'][i, 0])
        truth = clip['gt_visible'][start+1:, i]
        if start != 0 or not truth.any():
            raise ValueError('Expected a frame-0 point with visible post-query targets')
        sample = dict(video=clip['video'], queries=clip['queries'][col], gt_tracks=clip['gt_tracks'][:, col],
                      gt_visible=clip['gt_visible'][:, col])
        for name, run in runs.items():
            visible = run['pred_visible'][start+1:, i]
            yield dict(sequence=clip['name'], clip_id=clip['window_id'], point_id=point, role=role, tracker=name,
                       device=run['settings']['device'], scored_targets=len(truth), gt_visible_targets=int(truth.sum()),
                       false_visible=int((visible & ~truth).sum()), missed_visible=int((~visible & truth).sum()),
                       **evaluate_2d(sample, run['pred_tracks'][:, col], run['pred_visible'][:, col]))


def render(clip, runs, title, display_frames, points, rows, output):
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as path_effects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    colors = {'GT': '#39ff85', 'VGGT': '#ff54d9', 'CoTracker3': '#3be8ff'}
    h, w = clip['video'].shape[1:3]
    cols = {int(p): i for i, p in enumerate(clip['point_ids'])}
    time = {int(t): i for i, t in enumerate(clip['frame_indices'])}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=.025, right=.975, bottom=.22, top=.88, wspace=.04, hspace=.30)
    fig.suptitle(f'{clip["name"]}: {title}', fontsize=15, fontweight='bold', y=.97)
    fig.text(.5, .925, 'Original DAVIS point IDs: ' + '  |  '.join(f'{p} = {r}' for p, r in points), ha='center', fontsize=10)
    for ax, (source_id, note) in zip(axes.flat, display_frames, strict=True):
        t = time[source_id]
        ax.imshow(clip['video'][t]); ax.set_axis_off()
        ax.set_title(f'Frame {source_id} — {note}', fontsize=10.5, loc='left')
        states = []
        for pid, _ in points:
            col = cols[pid]
            gt_vis = clip['gt_visible'][t, col]
            gt_xy = clip['gt_tracks'][t, col]
            vg_vis = runs['VGGT']['pred_visible'][t, col]
            vg_xy = runs['VGGT']['pred_tracks'][t, col]
            ct_vis = runs['CoTracker3']['pred_visible'][t, col]
            ct_xy = runs['CoTracker3']['pred_tracks'][t, col]
            in_image = lambda p: 0 <= p[0] < w and 0 <= p[1] < h
            if gt_vis and in_image(gt_xy):
                ax.plot(*gt_xy, marker='o', fillstyle='none', ls='', mec=colors['GT'], mew=2, ms=13)
            if ct_vis and in_image(ct_xy):
                ax.plot(*ct_xy, marker='s', fillstyle='none', ls='', mec=colors['CoTracker3'], mew=1.6, ms=8)
            if in_image(vg_xy):
                ax.plot(*vg_xy, marker='x', ls='', color=colors['VGGT'], mew=1.8, ms=9)
                if not vg_vis:
                    ax.add_patch(Circle(vg_xy, 14, fill=False, color=colors['VGGT'], linestyle='--', lw=1.8))
            anchor = gt_xy if gt_vis else vg_xy
            if in_image(anchor):
                # Left-align close to the right edge to keep the ID in frame.
                right_edge = anchor[0] > w - 45
                ax.annotate(str(pid), anchor, xytext=(-10 if right_edge else 10, 7), textcoords='offset points',
                            ha='right' if right_edge else 'left', color='white', fontsize=10, fontweight='bold',
                            path_effects=[path_effects.withStroke(linewidth=2.3, foreground='black')])
            state = lambda flag: 'vis' if flag else 'occ'
            states.append(f'{pid}: GT {state(gt_vis)} · VGGT {state(vg_vis)} · CoTracker3 {state(ct_vis)}')
        ax.set_xlim(-.5, w-.5); ax.set_ylim(h-.5, -.5)
        ax.text(.5, -.036, '\n'.join(states), transform=ax.transAxes, ha='center', va='top', fontsize=8.5)
    handles = [Line2D([], [], marker=mark, ls='', color=colors[name], markerfacecolor='none', markersize=8, label=label)
               for name, mark, label in [('GT', 'o', 'GT if visible'), ('VGGT', 'x', 'VGGT (dashed ring = predicts occluded)'),
                                         ('CoTracker3', 's', 'CoTracker3 if predicted visible')]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .118), ncol=3, frameon=False, fontsize=9.5)
    text = []
    for point, role in points:
        scores = [f'{r["tracker"]} ' + ' / '.join(f'{100*r[m]:.2f}' for m in METRICS) for r in rows if r['point_id'] == point]
        text.append(f'Point {point} ({role}): ' + '    |    '.join(scores))
    fig.text(.5, .113, 'AJ / APD / OA (%) per point, over all eligible frames of the full video:', ha='center', va='top', fontsize=9.5)
    fig.text(.5, .090, '\n'.join(text), ha='center', va='top', fontsize=10, linespacing=1.45)
    fig.text(.5, .026, 'Frame 0 is the query, not scored. No GT marker on occluded frames. Only in-image markers are drawn.',
             ha='center', fontsize=8.5)
    with output.open('xb') as f:
        fig.savefig(f, format='png', dpi=160, facecolor='white')
    plt.close(fig)


def main():
    import os

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selections', type=Path, default=Path('data/selections/davis-frame0-control'))
    p.add_argument('--vggt-run', type=Path, default=Path('results/vggt-davis-anchored-wGsxBx'))
    p.add_argument('--control-run', type=Path, default=Path('results/davis-cotracker-control'))
    p.add_argument('--output', type=Path, required=True, help='New Git-ignored output directory')
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # rescore on CPU; no inference
    os.environ.setdefault('MPLBACKEND', 'Agg')
    out = require_ignored(args.output / 'scores.csv').parent
    if out.exists():
        p.error(f'Choose a new output directory: {out}')
    out.mkdir(parents=True, exist_ok=False)
    all_rows = []
    for index, (sequence, title, display_frames, points) in enumerate(EXAMPLES, 1):
        clip, runs = load_inputs(sequence, args.selections, args.vggt_run, args.control_run)
        rows = list(score_points(clip, runs, points))
        dest = require_ignored(out / f'{index:02d}-{sequence}.png')
        render(clip, runs, title, display_frames, points, rows, dest)
        all_rows.extend(rows)
        print(dest)
    with (out / 'scores.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    print(out / 'scores.csv')


if __name__ == '__main__':
    main()
