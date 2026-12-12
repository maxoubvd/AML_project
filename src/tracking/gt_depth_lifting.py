import numpy as np
from pathlib import Path

from src.tracking.base import Tracker3D
from src.tracking.lifting import lift_tracks


class GT2DDepthLifting(Tracker3D):
    """Depth upper bound: GT 2D tracks lifted with an estimated depth.

    The GT 3D tracks are projected to 2D with the GT intrinsics, then
    lifted back with the cached depth of one estimator (`vggt` or
    `depth_anything`). The GT visibility is reused, so the error comes
    from the depth alone. This is not a tracker: it reads the GT, so it
    sets `needs_sample` and `scripts/evaluate.py` calls `track_sample`
    instead of `track`.
    """

    needs_sample = True

    def __init__(self, estimator, cache_dir="cache/depth"):
        self.estimator = estimator
        self.cache_dir = Path(cache_dir)
        self.name = f"{estimator}_gt2d"

    def track(self, video, queries, intrinsics):
        raise NotImplementedError("Use track_sample: this oracle reads the GT")

    def track_sample(self, sample):
        path = self.cache_dir / self.estimator / f"{sample['name']}.npz"

        if not path.exists():
            raise FileNotFoundError(f"Missing depth cache: {path}")

        with np.load(path) as data:
            depth = data["depth"]

        gt = sample["gt_tracks"]
        visible = sample["gt_visible"]
        k = sample["intrinsics"]

        with np.errstate(divide="ignore", invalid="ignore"):
            uv = gt[..., :2] / gt[..., 2:3]
            uv = uv * k[:2] + k[2:]

        intrinsics = np.tile(k, (len(gt), 1))

        tracks = lift_tracks(uv, visible, depth, intrinsics)

        valid = np.isfinite(tracks).all(axis=-1)
        pred_visible = visible & valid & (tracks[..., 2] > 0)

        tracks = np.where(np.isfinite(tracks), tracks, 0)

        return tracks, pred_visible
