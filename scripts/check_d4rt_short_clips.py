"""Bounded DriveTrack control using official queries and the Step 1 jitter code.

Run with ``python -m scripts.check_d4rt_short_clips --help`` from the repo root.
Validation and cached analysis do not import a tracker or any model dependencies.
Each invocation requires a new output directory and refuses to overwrite files.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import PIL
from PIL import Image
import yaml

from scripts.analyze_d4rt_motion import analyze_sequence, summarize_jitter


SEQUENCES = {
    "tapvid3d_454855130179746819_4580_000_4600_000_3_Tp7NNR8Q4eUSddOseCBzfw": 24,
    "tapvid3d_4967385055468388261_720_000_740_000_2_E1nhanHGnZC0FABYuocLEg": 24,
    "tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA": 25,
}
REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "third_party/Open-d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/model.yaml"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_sample(name, dataset, max_frames):
    sources = sorted(dataset.rglob(f"{name}.npz"))
    require(len(sources) == 1, f"{name}: expected exactly one source file")
    source = sources[0]
    with np.load(source, allow_pickle=False) as data:
        for key in (
            "images_jpeg_bytes", "queries_xyt", "tracks_XYZ", "visibility",
            "fx_fy_cx_cy", "extrinsics_w2c",
        ):
            require(key in data, f"{name}: missing official annotation {key}")
        images = data["images_jpeg_bytes"]
        sizes = []
        for encoded in images:
            with Image.open(io.BytesIO(encoded)) as image:
                sizes.append(image.size)
        # Same official (x,y,t) -> (t,x,y) conversion as load_tapvid3d.
        queries = data["queries_xyt"][:, [2, 0, 1]].astype(np.float64)
        gt = data["tracks_XYZ"]
        gt_visible = data["visibility"].astype(bool)
        intrinsics = data["fx_fy_cx_cy"]
        extrinsics = data["extrinsics_w2c"]

    frames = len(sizes)
    require(frames == SEQUENCES[name], f"{name}: unexpected source frame count {frames}")
    require(3 <= frames <= max_frames, f"{name}: must have 3..{max_frames} frames")
    require(len(set(sizes)) == 1, f"{name}: inconsistent image dimensions")
    require(queries.shape == (256, 3), f"{name}: expected all 256 official queries")
    require(gt.shape == (frames, 256, 3), f"{name}: invalid GT track shape")
    require(gt_visible.shape == (frames, 256), f"{name}: invalid GT visibility shape")
    require(intrinsics.shape == (4,), f"{name}: invalid intrinsics shape")
    require(np.isfinite(intrinsics).all() and (intrinsics[:2] > 0).all(),
            f"{name}: invalid intrinsics values")
    require(extrinsics.shape == (frames, 4, 4) and np.isfinite(extrinsics).all(),
            f"{name}: invalid camera extrinsics")
    require(np.isfinite(queries).all(), f"{name}: non-finite official query")
    times = queries[:, 0]
    require(np.equal(times, np.floor(times)).all(), f"{name}: non-integral query time")
    require(((times >= 0) & (times < frames)).all(), f"{name}: query outside clip")
    require(np.isfinite(gt[gt_visible]).all(), f"{name}: non-finite visible GT")
    source_frames = times.astype(np.int64)
    require(gt_visible[source_frames, np.arange(256)].all(),
            f"{name}: official query lacks a visible GT source annotation")

    sample = {
        "name": name, "queries": queries, "gt_tracks": gt,
        "gt_visible": gt_visible, "intrinsics": intrinsics,
    }
    valid_gt = gt_visible & np.isfinite(gt).all(axis=-1)
    gt_triplets = valid_gt[:-2] & valid_gt[1:-1] & valid_gt[2:]
    report = {
        "sequence": name, "source": str(source.resolve()),
        "source_sha256": sha256(source), "frames": frames,
        "first_frame": 0, "last_frame": frames - 1,
        "image_width": sizes[0][0], "image_height": sizes[0][1],
        "official_queries": len(queries), "retained_queries": len(queries),
        "query_frame_min": int(times.min()), "query_frame_max": int(times.max()),
        "gt_valid_triplets": int(gt_triplets.sum()),
        "gt_points_with_triplets": int(gt_triplets.any(axis=0).sum()),
        "metadata_match": "exact", "expected_inference_path": "_run_full_clip_queries",
    }
    return sample, extrinsics, report


def read_cache(sample, predictions_dir):
    path = predictions_dir / f"{sample['name']}_predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        for key in ("queries", "gt_tracks", "gt_visible", "intrinsics"):
            require(key in data, f"{path.name}: missing {key}")
            require(data[key].shape == sample[key].shape and
                    np.array_equal(data[key], sample[key], equal_nan=True),
                    f"{path.name}: mismatch in {key}")
        tracks = data["tracks"]
        visible = data["visible"].astype(bool)
    require(tracks.shape == sample["gt_tracks"].shape, f"{path.name}: invalid tracks shape")
    require(visible.shape == sample["gt_visible"].shape, f"{path.name}: invalid visibility shape")
    return tracks, visible, path


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, frame):
    with path.open("x", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["validate", "cached", "infer"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/tapvid3d/drivetrack"))
    parser.add_argument("--tracker", choices=["d4rt"], default="d4rt")
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--sequences", nargs="+", choices=list(SEQUENCES), default=list(SEQUENCES))
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/3d"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.sequences) != 3 or set(args.sequences) != set(SEQUENCES):
        parser.error("Select each of the three existing DriveTrack sequences exactly once")
    # Match the shared loader's sorted order, including for permuted CLI names.
    args.sequences = sorted(SEQUENCES)
    if not 3 <= args.max_frames <= 32:
        parser.error("--max-frames must be between 3 and 32")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    started = time.perf_counter()
    with CONFIG.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    require(config["model"]["input"]["clip_frames"] == 32, "Expected the 32-frame checkpoint config")
    samples = []
    for name in args.sequences:
        sample, extrinsics, report = read_sample(name, args.data, args.max_frames)
        if args.mode != "infer":
            tracks, visible, cache = read_cache(sample, args.predictions_dir)
            report.update(cache=str(cache.resolve()), cache_sha256=sha256(cache))
        else:
            tracks = visible = None
        samples.append((sample, extrinsics, report, tracks, visible))

    # Claim a completely new directory before writing anything or invoking a model.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "mode": args.mode, "inference_executed": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable, "python_version": sys.version,
        "arguments": list(argv) if argv is not None else sys.argv[1:],
        "dependencies": {"numpy": np.__version__, "pandas": pd.__version__,
                         "Pillow": PIL.__version__, "PyYAML": yaml.__version__},
        "max_frames": args.max_frames, "checkpoint_clip_frames": 32,
        "config": str(CONFIG), "config_sha256": sha256(CONFIG),
        "audit_code_sha256": {
            str(path.relative_to(REPO)): sha256(path) for path in (
                Path(__file__).resolve(), REPO / "scripts/analyze_d4rt_motion.py",
                REPO / "src/datasets/tapvid3d.py", REPO / "src/tracking/d4rt.py",
                REPO / "third_party/Open-d4rt/infer_track_3d.py",
            )
        },
        "cache_generation_provenance": (
            "Generated by this invocation; checkpoint and current code hashes are recorded."
            if args.mode == "infer" else
            "Not recorded in existing caches; audit hashes describe current code only."
        ),
        "sequences": [],
    }
    tracker = None
    fresh_samples = None
    if args.mode == "infer":
        # Only this explicit mode imports the registry and constructs a tracker.
        import torch
        from scripts.evaluate import TRACKERS
        from src.datasets.tapvid3d import load_tapvid3d

        require(torch.cuda.is_available(), "CUDA is unavailable; refusing fresh inference")
        manifest["cuda"] = {
            "available": True, "torch": torch.__version__, "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        }
        fresh_samples = iter(load_tapvid3d(args.data, REPO / "configs/subsets/step1_d4rt.txt"))
        tracker = TRACKERS["3d"][args.tracker]()
        tracker.require_single_clip = True
        manifest["checkpoint_sha256"] = sha256(tracker.checkpoint)
        write_json(args.output_dir / "inference_preflight.json", manifest)

    point_frames = []
    for sample, extrinsics, report, tracks, visible in samples:
        if args.mode == "infer":
            loaded = next(fresh_samples)
            require(loaded["name"] == sample["name"], "Shared loader sequence order mismatch")
            for key in ("queries", "gt_tracks", "gt_visible", "intrinsics"):
                require(np.array_equal(loaded[key], sample[key], equal_nan=True),
                        f"Shared loader mismatch: {sample['name']} {key}")
            require(len(loaded["video"]) == report["frames"], "Shared loader frame count mismatch")
            print(f"START {sample['name']}: T={report['frames']}, official queries=256, CUDA required", flush=True)
            sequence_started = time.perf_counter()
            manifest["inference_executed"] = True
            tracks, visible = tracker.track(loaded["video"], loaded["queries"], loaded["intrinsics"])
            report["elapsed_seconds"] = time.perf_counter() - sequence_started
            report["execution"] = tracker.last_run_diagnostics
            require(report["execution"].get("observed_path") == "_run_full_clip_queries"
                    and report["execution"].get("anchor_clip") == 0,
                    "Fresh inference did not confirm a single-clip execution")
            write_json(args.output_dir / f"{sample['name']}_execution.json", report)
            print(f"DONE {sample['name']}: {report['elapsed_seconds']:.2f}s, observed single-clip path", flush=True)
            cache_path = args.output_dir / f"{sample['name']}_predictions.npz"
            with cache_path.open("xb") as handle:
                np.savez_compressed(handle, tracks=tracks, visible=visible,
                                    **{key: sample[key] for key in ("queries", "gt_tracks", "gt_visible", "intrinsics")})

        valid = (visible & sample["gt_visible"] & np.isfinite(tracks).all(axis=-1)
                 & np.isfinite(sample["gt_tracks"]).all(axis=-1))
        triplets = valid[:-2] & valid[1:-1] & valid[2:]
        report["joint_valid_triplets"] = int(triplets.sum())
        report["joint_points_with_triplets"] = int(triplets.any(axis=0).sum())
        require(report["joint_valid_triplets"] > 0, f"{sample['name']}: no valid triplets")
        manifest["sequences"].append(report)
        if args.mode != "validate":
            points = analyze_sequence(sample["name"], tracks, sample["gt_tracks"],
                                      visible, sample["gt_visible"], extrinsics)
            require(not points.empty, f"{sample['name']}: no valid jitter measurements")
            write_csv(args.output_dir / f"{sample['name']}_step1_motion.csv", points)
            point_frames.append(points)

    write_csv(args.output_dir / "validation.csv", pd.DataFrame(manifest["sequences"]))
    if point_frames:
        results = pd.concat(point_frames, ignore_index=True)
        report = summarize_jitter(results)
        write_csv(args.output_dir / "d4rt_step1_motion_all.csv", results)
        write_csv(args.output_dir / "d4rt_step1_motion_summary.csv", report)
        print(report.to_string(index=False))
    if args.mode == "infer":
        manifest["checkpoint_sha256_after"] = sha256(tracker.checkpoint)
        require(manifest["checkpoint_sha256_after"] == manifest["checkpoint_sha256"],
                "Checkpoint changed during the experiment")
    manifest["elapsed_seconds"] = time.perf_counter() - started
    write_json(args.output_dir / "manifest.json", manifest)
    for item in manifest["sequences"]:
        print(f"PASS {item['sequence']}: T={item['frames']}, official queries={item['official_queries']}, "
              f"joint triplets={item['joint_valid_triplets']}")
    print(f"Saved {args.mode} results to {args.output_dir}; inference={manifest['inference_executed']}")


if __name__ == "__main__":
    main()
