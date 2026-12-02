import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("results/3d")
output = folder / "figures_step1"
output.mkdir(exist_ok=True)

metrics = pd.read_csv(
    folder / "d4rt_step1_official.csv"
).set_index("name")

names = Path("configs/subsets/step1_d4rt.txt").read_text().split()

for file in [folder / f"{name}_predictions.npz" for name in names]:

    name = file.stem.replace("_predictions", "")
    motion_file = folder / f"{name}_step1_motion.csv"

    if not motion_file.exists():
        continue

    df = pd.read_csv(motion_file)

    candidates = df[df["valid_triplets"] >= 5]

    if candidates.empty:
        continue

    point = int(
        candidates.sort_values(
            "excess_jitter", ascending=False
        ).iloc[0]["point"]
    )

    with np.load(file) as data:
        pred = data["tracks"].astype(float)
        gt = data["gt_tracks"].astype(float)
        pv = data["visible"].astype(bool)
        gv = data["gt_visible"].astype(bool)

    valid = (
        pv & gv
        & np.isfinite(pred).all(axis=-1)
        & np.isfinite(gt).all(axis=-1)
    )

    pn = np.linalg.norm(pred, axis=-1)
    gn = np.linalg.norm(gt, axis=-1)

    mask = valid & (pn > 1e-8)

    if not mask.any():
        continue

    scale = np.median(gn[mask]) / np.median(pn[mask])

    pred *= scale

    sources = list(Path("data/tapvid3d").rglob(f"{name}.npz"))

    if len(sources) != 1:
        raise ValueError(f"Expected one source for {name}")

    with np.load(sources[0]) as original:
        extrinsics = original["extrinsics_w2c"]

    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]

    pred = np.einsum(
        "tji,tnj->tni", rotation,
        pred - translation[:, None, :]
    )

    gt = np.einsum(
        "tji,tnj->tni", rotation,
        gt - translation[:, None, :]
    )

    p = pred[:, point].copy()
    g = gt[:, point].copy()

    p[~valid[:, point]] = np.nan
    g[~valid[:, point]] = np.nan

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 8), sharex=True
    )

    for i, axis in enumerate(["X", "Y", "Z"]):

        axes[i].plot(
            g[:, i],
            label="Ground truth",
            color="black",
            linewidth=2
        )

        axes[i].plot(
            p[:, i],
            label="Open-D4RT",
            color="red",
            linewidth=1.5
        )

        axes[i].set_ylabel(f"{axis} (m)")
        axes[i].grid(alpha=0.25)
        axes[i].legend()

    axes[-1].set_xlabel("Frame")

    metric_name = name

    if name == "drivetrack":
        metric_name = (
            "tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA"
        )

    if metric_name in metrics.index:

        scores = metrics.loc[metric_name]

        fig.suptitle(
            f"World-coordinate tracking error - Point {point}\n"
            f"Sequence metrics: "
            f"3D-AJ: {scores['3D-AJ']:.2%} | "
            f"APD_3D: {scores['APD_3D']:.2%} | "
            f"OA: {scores['OA']:.2%}"
        )

    else:

        fig.suptitle(
            f"World-coordinate tracking error - Point {point}\n"
            "Sequence metrics unavailable"
        )

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    destination = output / f"{name}_trajectory.png"

    fig.savefig(destination, dpi=200)
    plt.close(fig)

    print("Saved:", destination)