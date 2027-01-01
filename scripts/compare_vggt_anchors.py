"""Compare VGGT anchor policies on one whole DAVIS video with fixed frame-0 queries.

This diagnostic is separate from the shared evaluator CLI and the Q6 protocol.
It uses the shared official scorer and writes raw scores plus portable bundles.
"""
import argparse
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from src.tracking.vggt import visibility_mask
from src.tracking.vggt_windows import DEFAULT_WINDOW_SIZE, parse_window_size

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('anchored', 'chained')


def worker(input_path, output_path, method, window_size, device):
    import torch

    from scripts.run_vggt import git_revision, sha256
    from src.tracking.vggt import VGGTTracker2D
    from src.tracking.vggt_chained import ChainedVGGTTracker2D

    cls = {'anchored': VGGTTracker2D, 'chained': ChainedVGGTTracker2D}[method]
    tracker = cls(device=device, window_size=window_size)
    with np.load(input_path, allow_pickle=False) as data:
        tracks, vis, conf = tracker.track_raw(data['video'], data['queries'])
    root = tracker.model_file.parents[2]
    settings = dict(tracker=tracker.name, method=method, window_size=window_size, device=device,
                    model_revision=git_revision(root) if (root / '.git').exists() else 'unknown',
                    model_file=str(tracker.model_file), checkpoint_sha256=sha256(tracker.checkpoint),
                    amp_dtype=str(tracker.amp_dtype), torch_version=str(torch.__version__),
                    visibility_rule=tracker.visibility_rule, visibility_threshold=tracker.visibility_threshold,
                    query_points='first-frame', bidirectional=False)
    if device == 'cuda':
        settings['gpu'] = torch.cuda.get_device_name()
    np.savez_compressed(output_path, tracks=tracks, vis=vis, conf=conf, settings=json.dumps(settings))


def compare(args):
    from src.datasets.tapvid import load_tapvid
    from src.evaluation.metrics import evaluate_2d
    from src.evaluation.predictions import save_prediction

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new diagnostic output path: {output}')
    with tempfile.TemporaryDirectory(prefix='vggt-anchor-') as tmp:
        staging = Path(tmp)
        subset = staging / 'subset.txt'
        subset.write_text(args.sequence + '\n')
        # Closing the loader releases the monolithic DAVIS archive before inference.
        with closing(load_tapvid(args.data, subset, query_points='first-frame')) as samples:
            clip = next(samples)
        frames = clip['frame_indices']
        if not np.array_equal(frames, np.arange(len(frames))) or not np.all(clip['queries'][:, 0] == 0):
            raise ValueError('Expected consecutive full-video frames and frame-0 queries.')
        clip['window_id'] = f'{clip["name"]}:0-{frames[-1]}:s1'
        truth = evaluate_2d(clip, clip['gt_tracks'], clip['gt_visible'])
        if not all(v == 1 for v in truth.values()):
            raise ValueError(f'GT sanity failed: {truth}')
        output.mkdir(parents=True, exist_ok=False)
        inputs = staging / 'input.npz'
        np.savez(inputs, video=clip['video'], queries=clip['queries'])
        print(f'{clip["window_id"]}: {len(frames)} frames, {len(clip["queries"])} frame-0 queries; GT OK', flush=True)
        with (output / 'scores.csv').open('x', newline='') as f:
            fields = ('sequence', 'frames', 'points', 'method', 'window_size', 'AJ', 'APD', 'OA')
            csv_writer = csv.DictWriter(f, fieldnames=fields)
            csv_writer.writeheader()
            for size in args.window_sizes:
                for method in args.methods:
                    w = 'full' if size is None else str(size)
                    dest = output / f'{method}_w{w}'
                    dest.mkdir()
                    raw_file = dest / 'raw.npz'
                    print(f'{method}: w={w}, {args.device}', flush=True)
                    subprocess.run([str(args.model_python.absolute()), '-m', 'scripts.compare_vggt_anchors',
                                    '_worker', str(inputs), str(raw_file), method, w, args.device],
                                   cwd=ROOT, env=args.worker_env, check=True)
                    with np.load(raw_file, allow_pickle=False) as raw:
                        tracks = raw['tracks']
                        settings = json.loads(raw['settings'].item())
                        visible = visibility_mask(raw['vis'], raw['conf'], settings['visibility_rule'],
                                                  settings['visibility_threshold'])
                    scores = save_prediction(dest / 'predictions.npz', clip, tracks, visible, settings)
                    csv_writer.writerow(dict(sequence=clip['name'], frames=len(frames), points=len(clip['queries']),
                                             method=method, window_size=w, **scores))
                    f.flush()
                    print('  ' + '  '.join(f'{key}={value:.2%}' for key, value in scores.items()), flush=True)
        print(f'Saved {output / "scores.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='Trusted TAP-Vid DAVIS pickle')
    p.add_argument('--sequence', required=True, help='DAVIS video name; evaluate from start to finish')
    p.add_argument('--output', type=Path, required=True, help='New output directory; never resume or overwrite')
    p.add_argument('--model-python', type=Path, default=Path(sys.executable), help='Python with PyTorch and VGGT dependencies')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--window-sizes', nargs='+', type=parse_window_size, default=[DEFAULT_WINDOW_SIZE],
                   help='Max frames per call, including anchor; use full for an unbounded pass')
    args = p.parse_args()
    if len(args.methods) != len(set(args.methods)) or len(args.window_sizes) != len(set(args.window_sizes)):
        p.error('Do not repeat methods or window sizes')
    args.worker_env = dict(os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # CPU scorer, without changing worker visibility
    compare(args)


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        _, _, inp, out, mode, w, dev = sys.argv
        worker(Path(inp), Path(out), mode, parse_window_size(w), dev)
    else:
        main()
