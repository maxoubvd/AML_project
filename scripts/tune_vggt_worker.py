"""Internal model worker for scripts.tune: receives only RGB and queries, never GT."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.run_vggt import git_revision, sha256
from src.tracking.vggt import VGGTTracker2D


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs='+', type=Path)
    p.add_argument('--window-size', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    model = VGGTTracker2D(window_size=args.window_size)
    root = model.model_file.parents[2]
    provenance = dict(window_size=model.window_size, bidirectional=model.bidirectional,
                      checkpoint_sha256=sha256(model.checkpoint), model_file=str(model.model_file),
                      model_revision=git_revision(root) if (root / '.git').exists() else 'unknown',
                      amp_dtype=str(model.amp_dtype))
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as data:
            tracks, vis, conf = model.track_raw(data['video'], data['queries'])
        np.savez_compressed(args.output / path.name, tracks=tracks, vis=vis, conf=conf)
    (args.output / 'model.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
