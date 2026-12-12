"""Internal model worker for scripts.tune: receives only RGB and queries, never GT."""
import argparse
from pathlib import Path

import numpy as np

from src.tracking.vggt import VGGTTracker2D


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs='+', type=Path)
    args = p.parse_args()
    model = VGGTTracker2D()
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as data:
            tracks, masks = model.track_visibility_candidates(data['video'], data['queries'])
        np.savez(path.with_suffix('.pred.npz'), tracks=tracks, **masks)


if __name__ == '__main__':
    main()
