"""Separate the error sources of "2D tracker + VGGT depth" on one TAPVid-3D sequence.

The same cached VGGT depth is lifted with every combination of
  - 2D positions: ground truth (projected GT 3D) or a tracker's,
  - visibility: ground truth or the tracker's,
  - intrinsics: the dataset's or VGGT's (from the depth cache),
and scored with `src.evaluation.metrics.evaluate_3d` (the code of
`scripts/evaluate.py`). Row A is the `vggt_gt2d` upper bound; row C is what
`Lifted3D` computed before it used the dataset intrinsics.

The 2D line per tracker scores its tracks against the projected GT with
`evaluate_2d` (query_mode "first", so frames before the query are not
scored): an indication only, not a table number.

Needs `cache/depth/vggt/<sequence>.npz` (from `Lifted3D` or
`src.models.depth.cache.estimate_cached`). Tracker predictions are cached in
`--out` and reused.

Example:
    python -m scripts.diagnose_3d_intrinsics --data data/tapvid3d \
        --subset configs/subsets/vggt_juggle_5.txt --trackers cotracker3,lk
"""

import argparse
from pathlib import Path

import numpy as np

from src.datasets.tapvid3d import load_tapvid3d
from src.evaluation.metrics import evaluate_2d, evaluate_3d
from src.tracking.lifted import _track_bidirectionally
from src.tracking.lifting import lift_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--subset", required=True, help="file with one sequence name")
    parser.add_argument("--trackers", default="", help="comma-separated: cotracker3, lk")
    parser.add_argument("--cache-dir", default="cache/depth")
    parser.add_argument("--out", default="cache/diagnose_3d")
    args = parser.parse_args()

    sample = next(load_tapvid3d(args.data, subset_file=args.subset))
    with np.load(Path(args.cache_dir) / "vggt" / f"{sample['name']}.npz") as cache:
        depth, k_vggt = cache["depth"], cache["intrinsics"]
    frames = len(sample["video"])
    k_data = np.tile(sample["intrinsics"], (frames, 1))
    gt, gt_vis = sample["gt_tracks"], sample["gt_visible"]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv_gt = gt[..., :2] / gt[..., 2:3] * sample["intrinsics"][:2] + sample["intrinsics"][2:]

    print(f"{sample['name']}: dataset K {np.round(sample['intrinsics'], 1)}, "
          f"VGGT K median {np.round(np.median(k_vggt, 0), 1)} "
          f"(fx {k_vggt[:, 0].min():.0f}-{k_vggt[:, 0].max():.0f})")

    def row(label, uv, visible, k):
        tracks = lift_tracks(uv, visible, depth, k)
        ok = np.isfinite(tracks).all(-1) & (tracks[..., 2] > 0)
        tracks = np.where(np.isfinite(tracks), tracks, 0).astype(np.float32)
        m = evaluate_3d(sample, tracks, visible & ok)
        print(f"{label:52s} 3D-AJ {m['3D-AJ']:.4f}  APD {m['APD_3D']:.4f}  OA {m['OA']:.4f}")

    row("A  GT uv + GT vis + dataset K (= vggt_gt2d)", uv_gt, gt_vis, k_data)
    row("B  GT uv + GT vis + VGGT K", uv_gt, gt_vis, k_vggt)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in filter(None, args.trackers.split(",")):
        path = out / f"{name}_{sample['name']}_bidir.npz"
        if path.is_file():
            with np.load(path) as data:
                uv, vis = data["tracks"], data["visible"]
        else:
            if name == "cotracker3":
                from src.tracking.cotracker import CoTracker3
                tracker = CoTracker3()
            elif name == "lk":
                from src.models.baselines.lk import LKTracker
                tracker = LKTracker()
            else:
                raise ValueError(f"unsupported tracker {name}")
            uv, vis = _track_bidirectionally(tracker, sample["video"], sample["queries"])
            np.savez(path, tracks=uv, visible=vis)

        m2 = evaluate_2d(dict(sample, gt_tracks=uv_gt, gt_visible=gt_vis), uv, vis)
        err = np.linalg.norm(uv - uv_gt, axis=-1)[gt_vis]
        print(f"--- {name}: 2D vs projected GT AJ {m2['AJ']:.3f} APD {m2['APD']:.3f} "
              f"OA {m2['OA']:.3f}, median error {np.nanmedian(err):.1f} px")
        row(f"C  {name} uv + {name} vis + VGGT K (old Lifted3D)", uv, vis, k_vggt)
        row(f"D  {name} uv + {name} vis + dataset K (new Lifted3D)", uv, vis, k_data)
        row(f"E  {name} uv + GT vis + dataset K", uv, gt_vis, k_data)
        row(f"F  GT uv + {name} vis + dataset K", uv_gt, vis, k_data)


if __name__ == "__main__":
    main()
