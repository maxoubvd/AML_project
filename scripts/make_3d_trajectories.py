"""Save TAPVid-3D predictions and plot selected tracks in a shared frame."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from src.datasets.tapvid3d import load_tapvid3d
from src.tracking.lifting import camera_to_world


DEFAULT_TRACKERS = (
    "lk_depth",
    "dino_sim_depth",
    "dino_cv_3d",
    "lk_dino_depth",
    "cotracker3_depth",
    "vggt_3d",
    "d4rt",
)
TRACKER_CHOICES = DEFAULT_TRACKERS
TRACKER_LABELS = {
    "lk_depth": "LK + VGGT depth",
    "dino_sim_depth": "DINOv3 similarity + depth",
    "dino_cv_3d": "DINOv3 + depth + 3D CV",
    "lk_dino_depth": "LK + DINOv3 + depth",
    "cotracker3_depth": "CoTracker3 + depth (CPU)",
    "vggt_3d": "VGGT 3D",
    "d4rt": "D4RT",
}


def _load_sample(data_dir, sequence):
    with tempfile.TemporaryDirectory() as temp_dir:
        subset_file = Path(temp_dir) / "sequence.txt"
        subset_file.write_text(sequence + "\n", encoding="utf-8")
        samples = list(load_tapvid3d(data_dir, subset_file))

    if len(samples) != 1 or samples[0]["name"] != sequence:
        raise ValueError(
            f"Expected exactly one {sequence!r} sample under {data_dir}"
        )

    files = sorted(Path(data_dir).rglob(f"{sequence}.npz"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one source archive for {sequence!r}; found {len(files)}"
        )
    with np.load(files[0], allow_pickle=False) as source:
        if "queries_xyt" not in source.files:
            raise ValueError(
                f"{sequence} has no official queries_xyt; refusing fallback queries"
            )
        official_queries = source["queries_xyt"][:, [2, 0, 1]]

    sample = samples[0]
    if not np.array_equal(sample["queries"], official_queries):
        raise ValueError(f"{sequence}: loader did not preserve official queries")
    if sample["gt_tracks"].shape[1] != len(sample["queries"]):
        raise ValueError(f"{sequence}: GT tracks and official queries differ")
    return sample


def _load_geometry(cache_dir, sample):
    path = Path(cache_dir) / "vggt" / f"{sample['name']}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing VGGT geometry cache: {path}")

    with np.load(path, allow_pickle=False) as cache:
        depth = np.asarray(cache["depth"])
        intrinsics = np.asarray(cache["intrinsics"])
        cam_to_world = np.asarray(cache["cam_to_world"])

    frame_count, height, width = sample["video"].shape[:3]
    if depth.shape != (frame_count, height, width):
        raise ValueError(f"{path}: depth shape does not match the video")
    if intrinsics.shape != (frame_count, 4):
        raise ValueError(f"{path}: intrinsics must have shape (T, 4)")
    if cam_to_world.shape != (frame_count, 4, 4):
        raise ValueError(f"{path}: cam_to_world must have shape (T, 4, 4)")
    if not (
        np.isfinite(depth).all()
        and np.isfinite(intrinsics).all()
        and np.isfinite(cam_to_world).all()
    ):
        raise ValueError(f"{path}: geometry cache contains non-finite values")
    if np.any(intrinsics[:, :2] <= 0):
        raise ValueError(f"{path}: invalid focal lengths")
    return depth, intrinsics, cam_to_world


def _array_digest(hasher, name, value):
    array = np.ascontiguousarray(value)
    hasher.update(name.encode("utf-8"))
    hasher.update(array.dtype.str.encode("ascii"))
    hasher.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    hasher.update(array.tobytes())


def _fingerprints(sample, geometry):
    sample_hash = hashlib.sha256()
    for key in ("video", "queries", "gt_tracks", "gt_visible", "intrinsics"):
        _array_digest(sample_hash, key, sample[key])

    geometry_hash = hashlib.sha256()
    for key, value in zip(
        ("depth", "intrinsics", "cam_to_world"), geometry
    ):
        _array_digest(geometry_hash, key, value)
    return sample_hash.hexdigest(), geometry_hash.hexdigest()


def _select_trajectory_indices(gt_tracks, gt_visible, count):
    if count < 1:
        raise ValueError("num_trajectories must be positive")
    valid = np.asarray(gt_visible, dtype=bool) & np.isfinite(gt_tracks).all(axis=-1)
    eligible = np.flatnonzero(valid.sum(axis=0) >= 2)
    if not len(eligible):
        raise ValueError("No GT trajectory has at least two valid visible frames")
    positions = np.linspace(
        0, len(eligible) - 1, num=min(count, len(eligible)), dtype=int
    )
    return eligible[positions]


def _official_median_scale(gt_tracks, gt_visible, pred_tracks, pred_visible):
    gt_tracks = np.asarray(gt_tracks)
    pred_tracks = np.asarray(pred_tracks)
    gt_visible = np.asarray(gt_visible, dtype=bool)
    pred_visible = np.asarray(pred_visible, dtype=bool)
    if gt_tracks.shape != pred_tracks.shape or gt_tracks.shape[-1] != 3:
        raise ValueError("GT and prediction tracks must have matching (T, N, 3) shapes")
    if gt_visible.shape != gt_tracks.shape[:2]:
        raise ValueError("GT visibility must match the track frame/point axes")
    if pred_visible.shape != gt_visible.shape:
        raise ValueError("Prediction visibility must match GT visibility")

    pred_norms = np.sqrt(
        np.maximum(1e-12, np.sum(np.square(pred_tracks), axis=-1))
    )
    gt_norms = np.sqrt(
        np.maximum(1e-12, np.sum(np.square(gt_tracks), axis=-1))
    )
    either_occluded = np.logical_or(~gt_visible, ~pred_visible)
    pred_norms = np.where(either_occluded, np.nan, pred_norms)
    gt_norms = np.where(either_occluded, np.nan, gt_norms)
    scale = np.nanmedian(gt_norms) / np.nanmedian(pred_norms)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot compute TAPVid-3D median scale from shared-visible points")
    return float(scale)


def _metadata(
    sequence, tracker_name, sample_fingerprint, geometry_fingerprint
):
    return {
        "format_version": 1,
        "sequence": sequence,
        "tracker": tracker_name,
        "sample_sha256": sample_fingerprint,
        "geometry_sha256": geometry_fingerprint,
        "query_protocol": "official queries_xyt; full query set",
        "prediction_coordinates": "per-frame camera XYZ",
        "world_reference": "cached VGGT cam_to_world; frame 0 anchored",
        "cotracker_device": "cpu" if tracker_name == "cotracker3_depth" else None,
    }


def _read_reusable_prediction(
    path, expected_metadata, sample, cam_to_world
):
    if not path.is_file():
        return None
    required = {
        "tracks",
        "visible",
        "gt_tracks",
        "gt_visible",
        "queries",
        "intrinsics",
        "cam_to_world",
        "tracks_world",
        "gt_tracks_world",
        "metadata_json",
    }
    with np.load(path, allow_pickle=False) as data:
        if not required.issubset(data.files):
            return None
        metadata = json.loads(str(data["metadata_json"].item()))
        if metadata != expected_metadata:
            return None
        for key in ("queries", "gt_tracks", "gt_visible", "intrinsics"):
            if not np.array_equal(data[key], sample[key], equal_nan=True):
                return None
        if data["tracks"].shape != sample["gt_tracks"].shape:
            return None
        if data["visible"].shape != sample["gt_visible"].shape:
            return None
        if data["tracks_world"].shape != sample["gt_tracks"].shape:
            return None
        if data["gt_tracks_world"].shape != sample["gt_tracks"].shape:
            return None
        if data["cam_to_world"].shape != (len(sample["video"]), 4, 4):
            return None
        if not np.allclose(data["cam_to_world"], cam_to_world, equal_nan=True):
            return None
        expected_world = camera_to_world(data["tracks"], cam_to_world)
        if not np.allclose(
            data["tracks_world"], expected_world, equal_nan=True
        ):
            return None
        return data["tracks"].copy(), data["visible"].astype(bool), data["tracks_world"].copy()


def _create_tracker(tracker_name, cache_dir):
    if tracker_name == "cotracker3_depth":
        from src.models.depth.vggt_depth import VGGTDepth
        from src.tracking.cotracker import CoTracker3
        from src.tracking.lifted import Lifted3D

        tracker = Lifted3D(
            CoTracker3(device="cpu"),
            VGGTDepth(),
            cache_dir=cache_dir,
        )
        return tracker

    from scripts.evaluate import TRACKERS

    if tracker_name == "vggt_3d":
        tracker = TRACKERS["3d"][tracker_name]("results/checkpoints/vggt_3d")
    elif tracker_name == "d4rt":
        # Same weights as "d4rt", which loads the 14 GB checkpoint in RAM, and
        # the tracker behind the D4RT row of the Q10 table.
        tracker = TRACKERS["3d"]["d4rt_stock"]()
    else:
        tracker = TRACKERS["3d"][tracker_name]()
    if hasattr(tracker, "cache_dir"):
        tracker.cache_dir = Path(cache_dir)
    return tracker


def _run_tracker(tracker, sample):
    if getattr(tracker, "needs_sample", False):
        tracks, visible = tracker.track_sample(sample)
    else:
        tracks, visible = tracker.track(
            sample["video"], sample["queries"], sample["intrinsics"]
        )
    tracks = np.asarray(tracks)
    visible = np.asarray(visible, dtype=bool)
    if tracks.shape != sample["gt_tracks"].shape:
        raise ValueError(
            f"{tracker.name}: expected tracks shape {sample['gt_tracks'].shape}, "
            f"got {tracks.shape}"
        )
    if visible.shape != sample["gt_visible"].shape:
        raise ValueError(
            f"{tracker.name}: expected visibility shape "
            f"{sample['gt_visible'].shape}, got {visible.shape}"
        )
    return tracks, visible


def _save_prediction(
    path,
    tracker_name,
    tracks,
    visible,
    sample,
    cam_to_world,
    metadata,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks_world = camera_to_world(tracks, cam_to_world)
    gt_tracks_world = camera_to_world(sample["gt_tracks"], cam_to_world)
    np.savez_compressed(
        path,
        tracks=tracks,
        visible=visible,
        gt_tracks=sample["gt_tracks"],
        gt_visible=sample["gt_visible"],
        queries=sample["queries"],
        intrinsics=sample["intrinsics"],
        cam_to_world=cam_to_world,
        tracks_world=tracks_world,
        gt_tracks_world=gt_tracks_world,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"Saved {tracker_name} predictions: {path}")


def _plot_trajectories(
    sample,
    cam_to_world,
    tracker_names,
    prediction_dir,
    figure_path,
    selection_path,
    num_trajectories,
):
    selected = _select_trajectory_indices(
        sample["gt_tracks"], sample["gt_visible"], num_trajectories
    )
    records = {}
    median_scales = {}
    for tracker_name in tracker_names:
        path = prediction_dir / tracker_name / f"{sample['name']}_predictions.npz"
        with np.load(path, allow_pickle=False) as data:
            tracks_camera = data["tracks"].copy()
            visible = data["visible"].astype(bool)
            if not np.allclose(
                data["cam_to_world"], cam_to_world, equal_nan=True
            ):
                raise ValueError(f"{path}: camera poses do not match this run")
            if tracks_camera.shape != sample["gt_tracks"].shape:
                raise ValueError(f"{path}: invalid camera-track shape")
        scale = _official_median_scale(
            sample["gt_tracks"],
            sample["gt_visible"],
            tracks_camera,
            visible,
        )
        tracks_world = camera_to_world(tracks_camera * scale, cam_to_world)
        records[tracker_name] = (tracks_world, visible, scale)
        median_scales[tracker_name] = scale
        print(f"{tracker_name}: official TAPVid-3D median scale x{scale:.6g}")

    gt_world = camera_to_world(sample["gt_tracks"], cam_to_world)
    gt_paths = {}
    plot_points = []
    for point_index in selected:
        valid = (
            sample["gt_visible"][:, point_index]
            & np.isfinite(gt_world[:, point_index]).all(axis=-1)
        )
        gt_paths[point_index] = np.where(
            valid[:, None], gt_world[:, point_index], np.nan
        )
        plot_points.append(gt_world[valid, point_index])

    for tracks_world, visible, _ in records.values():
        for point_index in selected:
            valid = (
                visible[:, point_index]
                & np.isfinite(tracks_world[:, point_index]).all(axis=-1)
            )
            if np.any(valid):
                plot_points.append(tracks_world[valid, point_index])

    visible_points = np.concatenate(plot_points, axis=0)
    point_min = visible_points.min(axis=0)
    point_max = visible_points.max(axis=0)
    center = (point_min + point_max) / 2
    half_range = float(np.max(point_max - point_min)) / 2
    half_range = 0.5 if half_range <= 1e-6 else half_range * 1.05
    axis_limits = [
        (float(value - half_range), float(value + half_range))
        for value in center
    ]

    query_times = sample["queries"][selected, 0].astype(np.intp)
    query_points = gt_world[query_times, selected]
    query_valid = (
        sample["gt_visible"][query_times, selected]
        & np.isfinite(query_points).all(axis=-1)
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    palette = plt.get_cmap("tab10")
    columns = 3
    rows = (len(tracker_names) + columns - 1) // columns
    figure, axes_grid = plt.subplots(
        rows,
        columns,
        figsize=(6 * columns, 6 * rows),
        subplot_kw={"projection": "3d"},
        squeeze=False,
    )
    axes = list(axes_grid.flat)
    for axis in axes[len(tracker_names):]:
        axis.set_visible(False)

    for method_index, tracker_name in enumerate(tracker_names):
        axis = axes[method_index]
        tracks_world, visible, scale = records[tracker_name]
        for selection_index, point_index in enumerate(selected):
            gt_path = gt_paths[point_index]
            axis.plot(
                gt_path[:, 0],
                gt_path[:, 1],
                gt_path[:, 2],
                color="black",
                linestyle="--",
                linewidth=2.2,
                label="Ground truth" if selection_index == 0 else None,
            )

            valid = (
                visible[:, point_index]
                & np.isfinite(tracks_world[:, point_index]).all(axis=-1)
            )
            path = np.where(
                valid[:, None], tracks_world[:, point_index], np.nan
            )
            axis.plot(
                path[:, 0],
                path[:, 1],
                path[:, 2],
                color=palette(method_index % 10),
                linewidth=1.35,
                alpha=0.85,
                label=(
                    TRACKER_LABELS[tracker_name]
                    if selection_index == 0
                    else None
                ),
            )

        if np.any(query_valid):
            axis.scatter(
                query_points[query_valid, 0],
                query_points[query_valid, 1],
                query_points[query_valid, 2],
                color="tab:orange",
                edgecolors="black",
                marker="o",
                s=30,
                label="Official query anchors",
            )

        axis.set_xlim(*axis_limits[0])
        axis.set_ylim(*axis_limits[1])
        axis.set_zlim(*axis_limits[2])
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=25, azim=-60)
        for axis_3d in (axis.xaxis, axis.yaxis, axis.zaxis):
            axis_3d.set_major_locator(MaxNLocator(5))
        axis.set_xlabel("Reference-frame X (m)")
        axis.set_ylabel("Reference-frame Y (m)")
        axis.set_zlabel("Reference-frame Z (m)")
        axis.set_title(
            f"{TRACKER_LABELS[tracker_name]}\nmedian scale x{scale:.3f}"
        )
        axis.legend(loc="upper left", fontsize="small")

    figure.suptitle(
        f"{sample['name']}: shared GT trajectories and official query anchors\n"
        "Official TAPVid-3D global median scaling; cached VGGT frame 0"
    )
    # tight_layout ignores the labels of 3D axes, so the margins are explicit.
    figure.subplots_adjust(
        left=0.02, right=0.96, bottom=0.04, top=0.9, wspace=0.12, hspace=0.22
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(
        json.dumps(
            {
                "sequence": sample["name"],
                "query_indices": selected.tolist(),
                "query_coordinates_txy": sample["queries"][selected].tolist(),
                "selection_rule": (
                    "Evenly spaced official query indices among GT tracks "
                    "visible in at least two finite frames."
                ),
                "methods": list(tracker_names),
                "median_scale_alignment": (
                    "Official TAPVid-3D scaling='median': one global norm ratio "
                    "per method over all shared-visible (T, N) camera-frame "
                    "points; predictions scaled before cam_to_world, GT unchanged."
                ),
                "method_scale_factors": median_scales,
                "coordinate_frame": (
                    "cached VGGT cam_to_world estimated frame; frame 0 anchored"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved trajectory selection: {selection_path}")
    print(f"Saved trajectory figure: {figure_path}")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=repo_root / "data" / "tapvid3d")
    parser.add_argument("--sequence", default="juggle_5")
    parser.add_argument("--cache-dir", type=Path, default=repo_root / "cache" / "depth")
    parser.add_argument(
        "--trackers",
        nargs="+",
        choices=TRACKER_CHOICES,
        default=list(DEFAULT_TRACKERS),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figure", type=Path, default=None)
    parser.add_argument("--num-trajectories", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir or (
        repo_root / "results" / "3d" / "q9" / args.sequence
    )
    figure_path = args.figure or (
        repo_root / "results" / "3d" / f"q9_{args.sequence}.png"
    )
    sample = _load_sample(args.data, args.sequence)
    geometry = _load_geometry(args.cache_dir, sample)
    _, _, cam_to_world = geometry
    sample_fingerprint, geometry_fingerprint = _fingerprints(sample, geometry)

    for tracker_name in args.trackers:
        path = output_dir / tracker_name / f"{sample['name']}_predictions.npz"
        metadata = _metadata(
            sample["name"],
            tracker_name,
            sample_fingerprint,
            geometry_fingerprint,
        )
        cached = None if args.force else _read_reusable_prediction(
            path, metadata, sample, cam_to_world
        )
        if cached is not None:
            print(f"Reusing validated {tracker_name} predictions: {path}")
            continue
        if args.plot_only:
            raise FileNotFoundError(
                f"No reusable {tracker_name} prediction at {path}; "
                "omit --plot-only to run that tracker"
            )

        tracker = _create_tracker(tracker_name, args.cache_dir)
        tracks, visible = _run_tracker(tracker, sample)
        _save_prediction(
            path,
            tracker_name,
            tracks,
            visible,
            sample,
            cam_to_world,
            metadata,
        )

    _plot_trajectories(
        sample,
        cam_to_world,
        args.trackers,
        output_dir,
        figure_path,
        output_dir / "selected_trajectories.json",
        args.num_trajectories,
    )


if __name__ == "__main__":
    main()
