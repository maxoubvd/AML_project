import numpy as np
import pandas as pd
from pathlib import Path

folder = Path("results/3d")
files = sorted(folder.glob("*_predictions.npz"))

summary = []

for file in files:

    with np.load(file) as data:
        pred = data["tracks"].astype(np.float64)
        gt = data["gt_tracks"].astype(np.float64)

        pred_vis = data["visible"].astype(bool)
        gt_vis = data["gt_visible"].astype(bool)

    valid = (
        pred_vis
        & gt_vis
        & np.isfinite(pred).all(axis=-1)
        & np.isfinite(gt).all(axis=-1)
    )

    pred_norm = np.linalg.norm(pred, axis=-1)
    gt_norm = np.linalg.norm(gt, axis=-1)

    scale_mask = valid & (pred_norm > 1e-8)

    if not scale_mask.any():
        print("No valid scale:", file.name)
        continue

    scale = (
        np.median(gt_norm[scale_mask])
        / np.median(pred_norm[scale_mask])
    )

    pred *= scale

    pred_jitter = np.linalg.norm(
        np.diff(pred, n=2, axis=0),
        axis=-1
    )

    gt_jitter = np.linalg.norm(
        np.diff(gt, n=2, axis=0),
        axis=-1
    )

    valid_triplets = (
        valid[:-2]
        & valid[1:-1]
        & valid[2:]
    )

    rows = []

    for point in range(pred.shape[1]):

        mask = valid_triplets[:, point]

        if not mask.any():
            continue

        pj = pred_jitter[mask, point].mean()
        gj = gt_jitter[mask, point].mean()

        rows.append({
            "point": point,
            "valid_triplets": int(mask.sum()),
            "pred_jitter": pj,
            "gt_jitter": gj,
            "excess_jitter": pj - gj,
        })

    df = pd.DataFrame(rows)

    if df.empty:
        print("No valid triplets:", file.name)
        continue

    name = file.stem.replace("_predictions", "")

    df.to_csv(
        folder / f"{name}_jitter.csv",
        index=False
    )

    pj = df["pred_jitter"].mean()
    gj = df["gt_jitter"].mean()

    summary.append({
        "sequence": name,
        "scale": scale,
        "points": len(df),
        "pred_jitter": pj,
        "gt_jitter": gj,
        "excess_jitter": pj - gj,
        "jitter_ratio": pj / gj if gj > 0 else np.nan,
    })

if not summary:
    raise ValueError("No valid sequences")

results = pd.DataFrame(summary)

results.to_csv(
    folder / "d4rt_jitter_summary.csv",
    index=False
)

print(results.to_string(index=False))

print("\nSaved: results/3d/d4rt_jitter_summary.csv")