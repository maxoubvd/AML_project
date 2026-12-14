"""One-window matched pilot. From AML_project, after installing requirements-eval.txt:

    data/pilot_eval_env/bin/python -m scripts.pilot_2d --output results/pilot_bike_packing

To consume an exact notebook selection, use --selection CLIP.npz instead of
--data/--sequence/--start/--length. --check-only prints IDs and scores GT only.
The CPU evaluator retains only the sampled clip, not the full archive, while a
fresh VGGT-environment process runs each model. Verified model bundles survive
later failures; rerun with --trackers cotracker3 if only the second model failed.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from src.tracking.vggt import DEFAULT_THRESHOLD, DEFAULT_VISIBILITY_RULE, VISIBILITY_RULES, validate_visibility_threshold
from src.tracking.vggt_windows import DEFAULT_WINDOW_SIZE, parse_window_size

ROOT = Path(__file__).resolve().parents[1]
CO_REV = '82e02e8029753ad4ef13cf06be7f4fc5facdda4d'
CO_HASH = '2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834'


def add_vggt_options(parser):
    parser.add_argument('--vggt-window-size', type=parse_window_size, default=DEFAULT_WINDOW_SIZE,
                        help='Max frames per VGGT call including the anchor; full for historical runs')
    parser.add_argument('--vggt-visibility-rule', choices=VISIBILITY_RULES, default=DEFAULT_VISIBILITY_RULE)
    parser.add_argument('--vggt-visibility-threshold', type=lambda s: validate_visibility_threshold(float(s)),
                        default=DEFAULT_THRESHOLD)


def worker(tracker_name, device, tmp, mode, window_size, visibility_rule, visibility_threshold):
    import torch
    from scripts.run_vggt import git_revision, sha256
    from src.tracking.comparison import track_cotracker_clip

    with np.load(tmp / 'input.npz', allow_pickle=False) as f:
        clip = {k: f[k] for k in f.files}
    if tracker_name == 'vggt' and mode != 'matched':
        raise ValueError('VGGT only supports matched mode')
    settings = dict(tracker=tracker_name, mode=mode,
                    device=device, torch_version=str(torch.__version__), coordinates='source pixels (x,y)',
                    query_time='zero-based index in sampled clip', visibility='boolean')
    if device == 'cuda':
        settings['gpu'] = torch.cuda.get_device_name()
    if tracker_name == 'vggt':
        from src.tracking.vggt import VGGTTracker2D
        tracker = VGGTTracker2D(device, window_size=window_size, visibility_rule=visibility_rule,
                                visibility_threshold=visibility_threshold)
        code_root = tracker.model_file.parents[2]
        settings.update(model_revision=git_revision(code_root) if (code_root / '.git').exists() else 'unknown',
                        model_file=str(tracker.model_file), checkpoint=tracker.checkpoint.name,
                        window_size=tracker.window_size, visibility_rule=tracker.visibility_rule,
                        checkpoint_sha256=sha256(tracker.checkpoint), amp_dtype=str(tracker.amp_dtype),
                        vis_threshold=tracker.visibility_threshold, bidirectional=tracker.bidirectional)
        tracks, visible = tracker.track(clip['video'], clip['queries'])
    else:
        from src.tracking.cotracker import CoTracker3
        torch.hub.set_dir(str(ROOT / 'data/pilot_model_cache/hub'))
        tracker = CoTracker3(device=device, revision=CO_REV)
        weights = Path(torch.hub.get_dir()) / 'checkpoints/scaled_offline.pth'
        digest = sha256(weights)
        if digest != CO_HASH:
            raise ValueError('Unexpected official CoTracker3 checkpoint digest.')
        settings.update(model_revision=CO_REV, checkpoint=weights.name, checkpoint_sha256=digest,
                        precision='float32', visibility_rule='stock offline predictor boolean output')
        tracks, visible = track_cotracker_clip(tracker, clip, mode=mode)
    np.savez(tmp / 'output.npz', tracks=tracks, visible=visible, settings=json.dumps(settings))


def invoke_worker(name, mode, device, model_python, stage, child_env, *, window_size=DEFAULT_WINDOW_SIZE,
                  visibility_rule=DEFAULT_VISIBILITY_RULE, visibility_threshold=DEFAULT_THRESHOLD):
    """Blocking call; the model process exits before arrays are returned to the evaluator."""
    subprocess.run([str(Path(model_python).absolute()), '-m', 'scripts.pilot_2d', '_worker',
                    name, device, str(stage), mode, 'full' if window_size is None else str(window_size),
                    visibility_rule, str(visibility_threshold)], check=True, cwd=ROOT, env=child_env)
    with np.load(stage / 'output.npz', allow_pickle=False) as raw:
        return raw['tracks'], raw['visible'], json.loads(raw['settings'].item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, help='Fresh prediction directory (required for inference)')
    add_vggt_options(p)
    p.add_argument('--selection', type=Path, help='Frozen sample_davis clip; never opens the DAVIS archive')
    p.add_argument('--check-only', action='store_true', help='Verify inputs and GT scoring without inference or writes')
    p.add_argument('--model-python', type=Path, default=ROOT.parent / 'vggt/venv/bin/python')
    p.add_argument('--data', type=Path)
    p.add_argument('--sequence')
    p.add_argument('--start', type=int)
    p.add_argument('--length', type=int)
    p.add_argument('--trackers', nargs='+', choices=['vggt', 'cotracker3'], default=['vggt', 'cotracker3'])
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = p.parse_args()
    if len(set(args.trackers)) != len(args.trackers):
        p.error('Choose each tracker only once.')
    if args.selection is not None and any(x is not None for x in (args.data, args.sequence, args.start, args.length)):
        p.error('--selection cannot be combined with archive sampling options')
    if not args.check_only and args.output is None:
        p.error('--output is required for inference')
    out = args.output.resolve() if args.output is not None else None
    if not args.check_only:
        for name in args.trackers:
            if any((out / f'{name}.{ext}').exists() for ext in ('npz', 'csv')):
                p.error(f'{name} output already exists; choose a fresh directory or just the remaining tracker.')
    child_env = dict(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # TF/JAX evaluator must not reserve the model GPU
    if args.selection is not None:
        from src.datasets.selection import load_selection
        clip = load_selection(args.selection)
    else:
        from src.datasets.tapvid import sample_davis
        clip, = sample_davis(args.data or ROOT / 'data/tapvid_davis/tapvid_davis/tapvid_davis.pkl',
                             video_names=args.sequence or 'bike-packing', clips_per_video=1,
                             frame_length=20 if args.length is None else args.length,
                             start_frame=6 if args.start is None else args.start)
    from src.evaluation.metrics import evaluate_2d
    from src.evaluation.predictions import save_prediction
    sanity = evaluate_2d(clip, clip['gt_tracks'], clip['gt_visible'])
    if not all(abs(v - 1.) < 1e-12 for v in sanity.values()):
        raise RuntimeError(f'GT sanity check failed: {sanity}')
    print(clip['window_id'], 'GT:', sanity, flush=True)
    if args.check_only:
        print('DAVIS frame IDs:', clip['frame_indices'].tolist(), 'point IDs:', clip['point_ids'].tolist())
        return
    # Do not let a resumed second tracker share a directory with a different selection.
    from src.evaluation.predictions import SAMPLE_KEYS, load_prediction
    for other in {'vggt', 'cotracker3'} - set(args.trackers):
        path = out / f'{other}.npz'
        if path.exists():
            previous = load_prediction(path)
            if (previous['settings']['window_id'] != clip['window_id']
                    or previous['settings']['query_points'] != clip['sampling']['query_points']
                    or any(not np.array_equal(previous[k], clip[k], equal_nan=True) for k in SAMPLE_KEYS)):
                p.error('Existing tracker output uses different inputs. Choose a fresh output directory.')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as stage:
        tmp = Path(stage)
        np.savez(tmp / 'input.npz', video=clip['video'], queries=clip['queries'])
        for name in args.trackers:
            tracks, visible, settings = invoke_worker(
                name, 'matched', args.device, args.model_python, tmp, child_env,
                window_size=args.vggt_window_size, visibility_rule=args.vggt_visibility_rule,
                visibility_threshold=args.vggt_visibility_threshold)
            sampling = clip['sampling']
            settings.update(sampling=sampling, query_points=sampling['query_points'], max_points=sampling['max_points'])
            scores = save_prediction(out / f'{name}.npz', clip, tracks, visible, settings)
            row = dict(window=clip['window_id'], tracker=name, mode='matched', frames=len(clip['video']),
                       queries=len(clip['queries']), **scores)
            with (out / f'{name}.csv').open('x', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=row, lineterminator='\n'); wr.writeheader(); wr.writerow(row)
            print(name, 'verified after reload:', scores, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5], parse_window_size(sys.argv[6]),
               sys.argv[7], float(sys.argv[8]))
    else:
        main()
