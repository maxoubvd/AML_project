"""Build the Step 4 training clips from the CoTracker3 Kubric release.

Source: https://huggingface.co/datasets/facebook/CoTracker3_Kubric (Apache-2.0),
about 5,870 sequences of 120 frames at 512x512, one ``NNNN.tar.gz`` per sequence.

For each sequence the script reads, straight from the archive and without
extracting it to disk:
- ``frames/*.png``: RGB frames;
- ``NNNN_trajs_2d.npy``: (N, 120, 2) pixel tracks on the 512x512 frames;
- ``NNNN_visibility.npy``: (N, 120) boolean flag that is True when the point is
  **occluded** (it is True for every point outside the image; CoTracker's own
  parser applies ``logical_not`` to it).
The pickled ``NNNN.npy`` and the depth maps are never read.

It then writes one ``.npz`` per clip, at the D4RT input size (32 frames,
256x256, frames resized with ``cv2.INTER_AREA`` like Open-D4RT's inference):
- ``video``: (T, 256, 256, 3) uint8;
- ``uv``: (N, T, 2) float32, coordinates normalised by (W - 1, H - 1), the
  convention of D4RT's ``uv_2d`` targets; values outside [0, 1] are off-screen;
- ``visible``: (N, T) bool;
- ``sequence``, ``start``, ``stride``: where the clip comes from.

One clip per frame stride (default 1, 2 and 3), at a random start, so that the
training set covers larger motions than Kubric's small per-frame motion. Tracks
are kept only if visible in at least one frame of the clip, then subsampled.

Run from the repo root, for example:

    python -m scripts.prepare_kubric --output data/kubric --first 0 --count 5

The split is by sequence (``--val-every``), so clips of one sequence never land
in both train and validation. Re-running skips sequences already written.
"""
import argparse
import io
import json
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE_URL = "https://huggingface.co/datasets/facebook/CoTracker3_Kubric/resolve/main/{:04d}.tar.gz"
SOURCE_SIZE = 512


def read_sequence(archive_path, seq_id):
    """Return frames (T, 512, 512, 3) uint8, tracks (N, T, 2) and visible (N, T)."""
    name = f"{seq_id:04d}"
    frames, tracks, occluded = {}, None, None
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            path = member.name
            if path.startswith(f"{name}/frames/") and path.endswith(".png"):
                index = int(Path(path).stem)
                data = tar.extractfile(member).read()
                frames[index] = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
            elif path == f"{name}/{name}_trajs_2d.npy":
                tracks = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
            elif path == f"{name}/{name}_visibility.npy":
                occluded = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
    if tracks is None or occluded is None or not frames:
        raise ValueError(f"{archive_path}: missing frames, tracks or visibility")
    if sorted(frames) != list(range(len(frames))):
        raise ValueError(f"{archive_path}: frame indices are not contiguous")
    video = np.stack([frames[i] for i in range(len(frames))])
    if video.shape[1:3] != (SOURCE_SIZE, SOURCE_SIZE):
        raise ValueError(f"{archive_path}: expected {SOURCE_SIZE}x{SOURCE_SIZE} frames, got {video.shape}")
    if tracks.shape[:2] != occluded.shape or tracks.shape[1] != len(video):
        raise ValueError(f"{archive_path}: inconsistent shapes {tracks.shape}, {occluded.shape}, {video.shape}")
    return video, tracks.astype(np.float32), ~occluded.astype(bool)


def make_clips(video, tracks, visible, *, clip_frames, size, strides, max_tracks, rng):
    """Yield (start, stride, clip_video, uv, clip_visible) for one sequence."""
    total = len(video)
    for stride in strides:
        span = (clip_frames - 1) * stride + 1
        if span > total:
            continue
        start = int(rng.integers(0, total - span + 1))
        idx = np.arange(start, start + span, stride)
        vis = visible[:, idx]
        keep = np.flatnonzero(vis.any(axis=1))
        if len(keep) == 0:
            continue
        if len(keep) > max_tracks:
            keep = np.sort(rng.choice(keep, max_tracks, replace=False))
        clip = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in video[idx]])
        uv = tracks[keep][:, idx] / (SOURCE_SIZE - 1)
        yield start, stride, clip, uv.astype(np.float32), vis[keep]


def download(seq_id, dest):
    request = urllib.request.Request(BASE_URL.format(seq_id), headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as f:
        expected = int(response.headers.get("Content-Length") or 0)
        size = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            size += len(chunk)
    if expected and size != expected:
        raise OSError(f"truncated download: {size} of {expected} bytes")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, default=0, help="first sequence id")
    p.add_argument("--count", type=int, required=True, help="number of sequences")
    p.add_argument("--clip-frames", type=int, default=32)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--strides", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--max-tracks", type=int, default=1024)
    p.add_argument("--val-every", type=int, default=20, help="every k-th sequence goes to validation")
    p.add_argument("--archive", type=Path, help="use this local archive instead of downloading (with --count 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retries", type=int, default=4, help="download attempts per sequence")
    args = p.parse_args()
    if args.archive and args.count != 1:
        p.error("--archive needs --count 1")

    for seq_id in range(args.first, args.first + args.count):
        split = "val" if seq_id % args.val_every == 0 else "train"
        out_dir = args.output / split
        done = out_dir / f"{seq_id:04d}.done"
        if done.exists():
            print(f"{seq_id:04d}: already done", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        for attempt in range(1, args.retries + 1):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    archive = args.archive or Path(tmp) / f"{seq_id:04d}.tar.gz"
                    if not args.archive:
                        download(seq_id, archive)
                    t1 = time.perf_counter()
                    video, tracks, visible = read_sequence(archive, seq_id)
                break
            except (OSError, EOFError, tarfile.ReadError) as err:
                # A dropped connection leaves a truncated archive: download it again
                if args.archive or attempt == args.retries:
                    raise
                wait = 30 * attempt
                print(f"{seq_id:04d}: attempt {attempt} failed ({err}), retrying in {wait}s", flush=True)
                time.sleep(wait)
        rng = np.random.default_rng([args.seed, seq_id])
        written = []
        for start, stride, clip, uv, vis in make_clips(
                video, tracks, visible, clip_frames=args.clip_frames, size=args.size,
                strides=args.strides, max_tracks=args.max_tracks, rng=rng):
            name = f"{seq_id:04d}_s{stride}_t{start:03d}.npz"
            np.savez(out_dir / name, video=clip, uv=uv, visible=vis,
                     sequence=seq_id, start=start, stride=stride)
            written.append(dict(file=name, tracks=int(len(uv)), visible_fraction=float(vis.mean())))
        done.write_text(json.dumps(written) + "\n")
        print(f"{seq_id:04d} -> {split}: {len(written)} clips, download {t1 - t0:.0f}s, "
              f"process {time.perf_counter() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
