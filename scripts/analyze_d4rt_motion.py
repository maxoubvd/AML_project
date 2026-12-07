import numpy as np
import pandas as pd
from pathlib import Path


def analyze_sequence(name, pred, gt, pred_vis, gt_vis, extrinsics):
    """Return the original Step 1 world-coordinate jitter rows for one sequence.

    Copy predictions before the original in-place scale alignment so callers'
    cached arrays remain raw. All jitter and static/moving calculations below
    follow the existing analysis unchanged.
    """
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    pred_vis = pred_vis.astype(bool)
    gt_vis = gt_vis.astype(bool)

    gt_valid = gt_vis & np.isfinite(gt).all(axis=-1)

    valid = (
        pred_vis
        & gt_valid
        & np.isfinite(pred).all(axis=-1)
    )

    pred_norm = np.linalg.norm(pred, axis=-1)
    gt_norm = np.linalg.norm(gt, axis=-1)

    scale_mask = valid & (pred_norm > 1e-8)

    if not scale_mask.any():
        return pd.DataFrame()

    scale = (
        np.median(gt_norm[scale_mask])
        / np.median(pred_norm[scale_mask])
    )

    pred *= scale

    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]

    pred_world = np.einsum(
        "tji,tnj->tni",
        rotation,
        pred - translation[:, None, :]
    )

    gt_world = np.einsum(
        "tji,tnj->tni",
        rotation,
        gt - translation[:, None, :]
    )

    pred_jitter = np.linalg.norm(
        np.diff(pred_world, n=2, axis=0),
        axis=-1
    )

    gt_jitter = np.linalg.norm(
        np.diff(gt_world, n=2, axis=0),
        axis=-1
    )

    valid_triplets = (
        valid[:-2]
        & valid[1:-1]
        & valid[2:]
    )

    rows = []

    for point in range(gt.shape[1]):

        trajectory = gt_world[gt_valid[:, point], point]

        if len(trajectory) < 3:
            continue

        center = np.median(trajectory, axis=0)

        motion = np.max(
            np.linalg.norm(trajectory - center, axis=-1)
        )

        category = "static" if motion <= 0.05 else "moving"

        mask = valid_triplets[:, point]

        if not mask.any():
            continue

        pj = pred_jitter[mask, point].mean()
        gj = gt_jitter[mask, point].mean()

        rows.append({
            "sequence": name,
            "point": point,
            "category": category,
            "gt_motion": motion,
            "valid_triplets": int(mask.sum()),
            "pred_jitter": pj,
            "gt_jitter": gj,
            "excess_jitter": pj - gj,
        })

    df = pd.DataFrame(rows)

    return df


def summarize_jitter(results):
    """Aggregate the unchanged point-level jitter by sequence and category."""
    return results.groupby(
        ["sequence", "category"]
    ).agg(
        points=("point", "count"),
        pred_jitter=("pred_jitter", "mean"),
        gt_jitter=("gt_jitter", "mean"),
        excess_jitter=("excess_jitter", "mean"),
    ).reset_index()


def main():
    folder = Path("results/3d")
    dataset = Path("data/tapvid3d")

    names = Path("configs/subsets/step1_d4rt.txt").read_text().split()
    files = [folder / f"{name}_predictions.npz" for name in names]

    summary = []

    for file in files:

        name = file.stem.replace("_predictions", "")

        sources = list(dataset.rglob(f"{name}.npz"))

        if len(sources) != 1:
            raise ValueError(f"Expected one source for {name}")

        with np.load(sources[0]) as original:
            if "extrinsics_w2c" not in original:
                print(f"Skipped {name}: no camera extrinsics")
                continue

            extrinsics = original["extrinsics_w2c"]

        with np.load(file) as data:
            pred = data["tracks"]
            gt = data["gt_tracks"]
            pred_vis = data["visible"]
            gt_vis = data["gt_visible"]

        df = analyze_sequence(name, pred, gt, pred_vis, gt_vis, extrinsics)

        if df.empty:
            continue

        df.to_csv(
            folder / f"{name}_step1_motion.csv",
            index=False
        )

        summary.append(df)

    if not summary:
        raise ValueError("No valid results")

    results = pd.concat(summary, ignore_index=True)

    results.to_csv(
        folder / "d4rt_step1_motion_all.csv",
        index=False
    )

    report = summarize_jitter(results)

    report.to_csv(
        folder / "d4rt_step1_motion_summary.csv",
        index=False
    )

    print(report.to_string(index=False))

    print("\nSaved: results/3d/d4rt_step1_motion_summary.csv")


if __name__ == "__main__":
    main()
