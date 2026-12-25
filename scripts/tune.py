"""Grid search of a 2D baseline's hyper-parameters on the DAVIS tuning subset.

The tuning sequences (configs/subsets/davis_tuning.txt) are kept out of the
evaluation subsets, so the reported scores are not tuned on the test data.
Configurations are ranked by AJ, the main TAP-Vid metric.

Usage (from the repository root):
    python -m scripts.tune --tracker lk --data data/tapvid_davis/tapvid_davis/tapvid_davis.pkl
"""
import argparse
import importlib
import hashlib
import json
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from src.tracking.vggt_windows import DEFAULT_WINDOW_SIZE, validate_window_size
from src.datasets.tapvid import load_tapvid
from src.evaluation.metrics import evaluate_2d

# tracker name -> (module, class, grid)
SEARCHES = {
    "lk": ("src.models.baselines.lk", "LKTracker", {
        "win_size": [15, 21, 31],
        "max_level": [2, 3, 4],
        "fb_threshold": [1.0, 2.0, 4.0],
    }),
    "dino_sim": ("src.models.baselines.dino_similarity", "DinoSimilarityTracker", {
        "vis_threshold": [0.7, 0.75, 0.8, 0.85, 0.9],
        "tau": [0.01, 0.02],
    }),
    "dino_proto": ("src.models.baselines.dino_prototype", "DinoPrototypeTracker", {
        "vis_threshold": [0.75, 0.8, 0.85],
        "update_threshold": [0.85, 0.9, 0.95],
        "momentum": [0.02, 0.05],
        "neighbourhood": [0.0, 0.25],
    }),
    "lk_dino": ("src.models.baselines.lk_dino", "LKDinoTracker", {
        "sim_threshold": [0.6, 0.7, 0.8, 0.85],
        "search_radius": [3, 5, 8],
    }),
    "dino_cv": ("src.models.baselines.dino_cv", "DinoConstantVelocityTracker", {
        "vis_threshold": [0.7, 0.75, 0.8, 0.85, 0.9],
        "search_radius": [2, 3, 4],
    }),
}


TUNING_SUBSET = Path(__file__).resolve().parents[1] / 'configs/subsets/davis_tuning.txt'


VGGT_THRESHOLDS = tuple(i / 10 for i in range(1, 10))


def _sample_digest(sample):
    digest = hashlib.sha256()
    for key in ('video', 'queries', 'gt_tracks', 'gt_visible'):
        a = np.ascontiguousarray(sample[key])
        digest.update(repr((key, a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def _file_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tune_vggt(samples, model_python, cache, *, reuse=False, window_size=DEFAULT_WINDOW_SIZE,
              thresholds=VGGT_THRESHOLDS):
    """Infer once; publish only a complete cache. Explicit reuse never launches a worker."""
    from src.tracking.vggt import VISIBILITY_RULES, visibility_mask

    window_size = validate_window_size(window_size)
    if window_size is None or not thresholds or not all(np.isfinite(t) and 0 <= t <= 1 for t in thresholds):
        raise ValueError('Expected a finite window size and thresholds in [0,1]')
    cache = Path(cache)
    names = [s['name'] for s in samples]
    if not names or len(set(names)) != len(names):
        raise ValueError('Expected distinct tuning videos')
    inputs_id = dict(schema=1, window_size=window_size, bidirectional=False,
                     samples=[(dict(name=s['name'], sha256=_sample_digest(s))) for s in samples])
    if not reuse:
        if cache.exists():
            raise FileExistsError(f'{cache} exists; use --reuse-raw to rescore it, or a fresh --raw-cache')
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent, prefix='.vggt-tuning-') as tmp:
            staged = Path(tmp) / 'outputs'; staged.mkdir()
            paths = [Path(tmp) / f'{i}.npz' for i in range(len(samples))]
            for path, s in zip(paths, samples):
                np.savez(path, video=s['video'], queries=s['queries'])
            subprocess.run([model_python, '-m', 'scripts.tune_vggt_worker', '--output', staged,
                            '--window-size', str(window_size), *paths], check=True)
            files = [p.name for p in paths] + ['model.json']
            receipt = dict(inputs=inputs_id, files={f: _file_digest(staged / f) for f in files})
            (staged / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
            staged.rename(cache)
    receipt = json.loads((cache / 'manifest.json').read_text())
    files = ['model.json', *(f'{i}.npz' for i in range(len(samples)))]
    if receipt['inputs'] != inputs_id or any(_file_digest(cache / f) != receipt['files'][f] for f in files):
        raise ValueError('Raw cache does not match these DAVIS inputs/window size, or its files have changed.')
    model = json.loads((cache / 'model.json').read_text())
    if model['window_size'] != window_size or model['bidirectional']:
        raise ValueError('Unexpected inference policy in raw cache')
    # Stable AJ sorting later prefers vis on a tie, then the threshold closest to 0.5.
    candidates = itertools.product(VISIBILITY_RULES, sorted(set(thresholds), key=lambda t: (abs(t-.5), t)))
    scores = {candidate: [] for candidate in candidates}
    for i, sample in enumerate(samples):
        with np.load(cache / f'{i}.npz', allow_pickle=False) as pred:
            tracks, vis, conf = (pred[k] for k in ('tracks', 'vis', 'conf'))
        if tracks.shape != sample['gt_tracks'].shape or vis.shape != tracks.shape[:2] or conf.shape != vis.shape:
            raise ValueError(f'Raw output shape mismatch for {names[i]}')
        for (rule, tau), values in scores.items():
            values.append(evaluate_2d(sample, tracks, visibility_mask(vis, conf, rule, tau)))
    return [dict(visibility_rule=rule, visibility_threshold=tau, window_size=window_size,
                 raw_cache=str(cache), checkpoint_sha256=model['checkpoint_sha256'],
                 **pd.DataFrame(values).mean(skipna=False).to_dict()) for (rule, tau), values in scores.items()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracker", choices=sorted([*SEARCHES, 'vggt']), required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", default="configs/subsets/davis_tuning.txt")
    parser.add_argument('--model-python', help='VGGT model environment; default: current Python')
    parser.add_argument('--raw-cache', type=Path, help='VGGT raw-output cache directory')
    parser.add_argument('--reuse-raw', action='store_true', help='Only rescore existing verified VGGT outputs')
    parser.add_argument('--vggt-window-size', type=int, help='Inference window for tuning; default: registry setting')
    parser.add_argument('--thresholds', type=float, nargs='+', help='VGGT thresholds; default: 0.1 through 0.9')
    args = parser.parse_args()

    if args.tracker == 'vggt':
        if sorted(Path(args.subset).read_text().split()) != sorted(TUNING_SUBSET.read_text().split()):
            parser.error('VGGT visibility tuning requires the five sequences in davis_tuning.txt')
        samples = list(load_tapvid(args.data, args.subset))
        w = DEFAULT_WINDOW_SIZE if args.vggt_window_size is None else args.vggt_window_size
        cache = args.raw_cache or Path('results/2d/tuning') / f'vggt_raw_w{w}'
        rows = tune_vggt(samples, args.model_python or sys.executable, cache, reuse=args.reuse_raw,
                         window_size=w, thresholds=args.thresholds or VGGT_THRESHOLDS)
        if not all(np.isfinite(row['AJ']) for row in rows):
            raise ValueError('Nonfinite tuning AJ; cannot select a visibility rule.')
    else:
        if args.model_python or args.raw_cache or args.reuse_raw or args.vggt_window_size is not None or args.thresholds:
            parser.error('Model-worker, raw-cache, window and threshold options are only supported for VGGT')
        module, cls_name, grid = SEARCHES[args.tracker]
        cls = getattr(importlib.import_module(module), cls_name)
        samples = list(load_tapvid(args.data, args.subset))
        rows = []
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values))
            tracker = cls(**params)
            scores = [evaluate_2d(s, *tracker.track(s["video"], s["queries"])) for s in samples]
            mean = pd.DataFrame(scores).mean().to_dict()
            rows.append({**params, **mean})
            print(params, {k: round(v, 4) for k, v in mean.items()})

    df = pd.DataFrame(rows).sort_values('AJ', ascending=False, kind='stable')
    output = Path("results") / "2d" / "tuning"
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / f"{args.tracker}_grid.csv", index=False)
    print("\nBest by AJ:\n", df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
