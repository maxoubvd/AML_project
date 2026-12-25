"""Sequential evaluation of frozen DAVIS clips. Run from AML_project, for example:

data/pilot_eval_env/bin/python -m scripts.batch_2d --clips data/selections/my_selection \
    --output results/my_batch --cotracker-modes matched standard-offline suffix-all whole-group

Add --dry-run to inspect work without writes/inference. Re-run the same command
for verified resume. Only paths are queued. Each model call uses a fresh process.
"""
import argparse
import csv
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from scripts.pilot_2d import ROOT, add_vggt_options, invoke_worker
from scripts.run_vggt import sha256
from src.datasets.selection import load_selection
from src.evaluation.predictions import SAMPLE_KEYS, load_prediction, save_prediction, score_prediction
from src.tracking.comparison import MODES, pass_signature


@contextmanager
def exclusive_queue(output):
    """Lock the output directory while publishing; the OS releases this on interruption."""
    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f'Another queue is writing to {output}') from e
        yield
    finally:
        os.close(fd)


def verify(folder, clip, identity):
    """Reject partial, unrelated, or damaged jobs. Never repair by overwriting."""
    try:
        receipt = json.loads((folder / 'complete.json').read_text())
        stored = receipt['identity']
        if stored.get('tracker') == 'vggt':
            stored.setdefault('window_size', None)  # Legacy jobs always used full suffixes.
            stored.setdefault('visibility_rule', 'vis')
            stored.setdefault('vis_threshold', 0.5)
        if stored != identity:
            raise ValueError('selection, device, model, mode or schema differs')
        for file in ('predictions.npz', 'scores.csv'):
            if sha256(folder / file) != receipt['sha256'][file]:
                raise ValueError(f'{file} checksum mismatch')
        path = folder / 'predictions.npz'
        b = load_prediction(path)
        s = b['settings']
        if (any(s[k] != identity[k] for k in ('selection_sha256', 'device', 'tracker', 'mode'))
                or (s['tracker'] == 'vggt' and (s.get('window_size') != identity['window_size']
                    or s.get('visibility_rule', 'vis') != identity['visibility_rule']
                    or s.get('vis_threshold', 0.5) != identity['vis_threshold']))
                or s['window_id'] != clip['window_id'] or s['sampling'] != clip['sampling']
                or not np.array_equal(b['image_hw'], clip['video'].shape[1:3])
                or any(not np.array_equal(b[k], clip[k], equal_nan=True) for k in SAMPLE_KEYS)):
            raise ValueError('saved inputs/settings differ from the requested job')
        scores = score_prediction(path, video=clip['video'])
        with (folder / 'scores.csv').open(newline='') as f:
            row, = csv.DictReader(f)
        if any(float(row[k]) != value for k, value in scores.items()):
            raise ValueError('saved scores do not reproduce')
    except Exception as e:
        raise ValueError(f'Incomplete, incompatible or invalid job at {folder}: {e}. '
                         'Nothing overwritten; inspect it or choose a fresh output directory.') from e


def publish(folder, clip, identity, result, reused):
    tracks, visible, settings = result
    if settings['tracker'] != identity['tracker'] or settings['device'] != identity['device'] or (
            settings['mode'] != (reused or identity['mode'])):
        raise ValueError('Worker or reused prediction does not match the requested tracker/device/mode.')
    if identity['tracker'] == 'vggt' and any(settings[k] != identity[k] for k in
                                              ('window_size', 'visibility_rule', 'vis_threshold')):
        raise ValueError('Worker VGGT inference settings differ from requested job.')
    sampling = clip['sampling']
    settings = dict(settings, selection_sha256=identity['selection_sha256'], mode=identity['mode'],
                    sampling=sampling, query_points=sampling['query_points'],
                    max_points=sampling['max_points'], reused_from_mode=reused)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Publish a whole directory at once, on the same filesystem. A failed stage
    # cannot appear as a completed job and cannot invalidate earlier results.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.pending-') as tmp:
        job = Path(tmp) / 'job'; job.mkdir()
        scores = save_prediction(job / 'predictions.npz', clip, tracks, visible, settings)
        row = dict(window=clip['window_id'], tracker=settings['tracker'], mode=settings['mode'],
                   frames=len(clip['video']), points=len(clip['queries']), reused_from_mode=reused or '', **scores)
        with (job / 'scores.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n'); writer.writeheader(); writer.writerow(row)
        receipt = dict(identity=identity, sha256={k: sha256(job / k) for k in ('predictions.npz', 'scores.csv')})
        (job / 'complete.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if folder.exists():
            raise FileExistsError(folder)
        job.rename(folder)


def process_clip(path, args, child_env):
    digest = sha256(path)
    folder = args.output / f'{path.stem}-{digest[:16]}'
    clip = load_selection(path)
    print(f'{path.name}: {clip["window_id"]}, {len(clip["point_ids"])} points → {folder}', flush=True)
    if folder.exists():
        for stale in folder.rglob('.pending-*'):
            print(f'  Ignoring unfinished staging directory: {stale}', flush=True)
    with ExitStack() as stack:
        stage = None
        for tracker in args.trackers:
            modes = ['matched'] if tracker == 'vggt' else args.cotracker_modes
            known = {}
            def identity(mode):
                ident = dict(schema=1, tracker=tracker, mode=mode, device=args.device, selection_sha256=digest)
                if tracker == 'vggt':
                    ident.update(window_size=args.vggt_window_size, visibility_rule=args.vggt_visibility_rule,
                                 vis_threshold=args.vggt_visibility_threshold)
                return ident
            # Inspect existing equivalent modes even if not requested on this invocation.
            signatures = {m: pass_signature(clip, m) for m in modes}
            verified = set()
            for m in (('matched',) if tracker == 'vggt' else MODES):
                dest = folder / tracker / m
                if dest.exists() and pass_signature(clip, m) in signatures.values():
                    verify(dest, clip, identity(m)); verified.add(m)
                    known.setdefault(pass_signature(clip, m), m)
            for mode in modes:
                dest = folder / tracker / mode
                key = signatures[mode]
                source = known.get(key)
                action = 'SKIP (verified)' if mode in verified else f'REUSE {source}' if source else 'RUN'
                print(f'  {tracker}/{mode}: {action}', flush=True)
                if mode not in verified and not args.dry_run:
                    if source:
                        other = load_prediction(folder / tracker / source / 'predictions.npz')
                        result = other['pred_tracks'], other['pred_visible'], other['settings']
                    else:
                        if stage is None:
                            folder.mkdir(parents=True, exist_ok=True)
                            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder, prefix='.pending-')))
                            np.savez(stage / 'input.npz', video=clip['video'], queries=clip['queries'])
                        result = invoke_worker(
                            tracker, mode, args.device, args.model_python, stage, child_env,
                            window_size=args.vggt_window_size, visibility_rule=args.vggt_visibility_rule,
                            visibility_threshold=args.vggt_visibility_threshold)
                    publish(dest, clip, identity(mode), result, source)
                known.setdefault(key, mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clips', nargs='+', type=Path, required=True, help='Frozen NPZ paths or selection directories (sorted *.npz)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--trackers', nargs='+', choices=['vggt', 'cotracker3'], default=['vggt', 'cotracker3'])
    p.add_argument('--cotracker-modes', nargs='+', choices=MODES, help='Default: matched')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--model-python', type=Path, default=ROOT.parent / 'vggt/venv/bin/python')
    add_vggt_options(p)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.cotracker_modes and 'cotracker3' not in args.trackers:
        p.error('--cotracker-modes requires cotracker3')
    args.cotracker_modes = args.cotracker_modes or ['matched']
    if any(len(x) != len(set(x)) for x in (args.trackers, args.cotracker_modes)):
        p.error('Repeated tracker or mode')
    paths = []
    for arg in args.clips:
        inputs = sorted(arg.glob('*.npz')) if arg.is_dir() else [arg]
        if not inputs or not all(i.is_file() for i in inputs):
            p.error(f'No frozen selections found at {arg}')
        paths.extend(i.resolve() for i in inputs)
    if len(set(paths)) != len(paths):
        p.error('Repeated selection path')
    args.output = args.output.resolve()
    child_env = dict(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # evaluator on CPU, preserve model environment
    with ExitStack() as stack:
        if not args.dry_run:
            stack.enter_context(exclusive_queue(args.output))
        for path in paths:
            process_clip(path, args, child_env)  # all clip references released on return


if __name__ == '__main__':
    main()
