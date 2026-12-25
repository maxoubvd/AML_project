"""Cache the frozen D4RT encoder output for every Kubric training clip (Step 4).

D4RT splits into an encoder (40-layer ViT-g, about 1B parameters) that turns
the clip into a set of memory tokens, and a light decoder that answers each
query by cross-attending to those tokens. The extension trains the decoder
only, so the encoder output never changes: we compute it once per clip and
store it in fp16 under ``<out>/<split>/<clip>.npy``.

Run from the repo root, for example:

    python -m scripts.cache_d4rt_memory --clips data/kubric --out cache/d4rt_memory
    python -m scripts.cache_d4rt_memory --clips data/kubric --out cache/d4rt_memory --check 3

``--check N`` decodes random GT queries of N cached clips twice, once from the
cached memory and once through a full forward pass, and prints the largest
difference of the 2D prediction in pixels (256x256 frames). It writes nothing.
Clips already cached are skipped, so the command can be re-run after new clips.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.datasets.kubric import KubricClips
from src.models.d4rt_inprocess import load_d4rt, video_tensor


def encode(model, video, device):
    """Return the memory tokens (tokens, dim) of one clip, computed under fp16 autocast."""
    frames = video_tensor(video, device)
    aspect = torch.tensor([[video.shape[2] / video.shape[1]]], device=device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        memory = model.encode_video(frames, aspect_ratio=aspect)
    return memory[0].to(torch.float16).cpu().numpy()


def sample_queries(sample, count, rng, device):
    """Random (track, source frame, target frame) queries with t_cam = t_tgt."""
    visible = sample["visible"]
    track, t_src = np.nonzero(visible)
    pick = rng.choice(len(track), size=min(count, len(track)), replace=False)
    track, t_src = track[pick], t_src[pick]
    t_tgt = rng.integers(0, visible.shape[1], size=len(track))
    uv = sample["uv"][track, t_src]
    query = {
        "u": torch.tensor(uv[:, 0], device=device).view(1, -1),
        "v": torch.tensor(uv[:, 1], device=device).view(1, -1),
        "t_src": torch.tensor(t_src, device=device).view(1, -1),
        "t_tgt": torch.tensor(t_tgt, device=device).view(1, -1),
        "t_cam": torch.tensor(t_tgt, device=device).view(1, -1),
    }
    return query


def check(model, dataset, out_dir, count, device):
    rng = np.random.default_rng(0)
    for index in rng.choice(len(dataset), size=min(count, len(dataset)), replace=False):
        sample = dataset[index]
        cached = out_dir / f"{sample['name']}.npy"
        if not cached.exists():
            print(f"{sample['name']}: not cached yet, skipped")
            continue
        frames = video_tensor(sample["video"], device)
        aspect = torch.tensor([[sample["video"].shape[2] / sample["video"].shape[1]]], device=device)
        query = sample_queries(sample, 256, rng, device)
        memory = torch.from_numpy(np.load(cached)).to(device).unsqueeze(0)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            from_cache = model.decode_queries(video=frames, query=query, memory=memory)
            full = model({"video": frames, "query": query, "aspect_ratio": aspect})
        size = sample["video"].shape[1] - 1
        diff = (from_cache["uv_2d"].float() - full["uv_2d"].float()).abs().max().item() * size
        vis = ((from_cache["visibility"] > 0) != (full["visibility"] > 0)).float().mean().item()
        print(f"{sample['name']}: max 2D difference {diff:.4f} px, visibility flips {vis:.4%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--check", type=int, default=0, help="verify N cached clips instead of caching")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (fp16 autocast, ViT-g encoder).")
    device = torch.device("cuda")
    model = load_d4rt(device=device)

    for split in args.splits:
        dataset = KubricClips(args.clips, split)
        out_dir = args.out / split
        if args.check:
            check(model, dataset, out_dir, args.check, device)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [i for i, f in enumerate(dataset.files) if not (out_dir / f"{f.stem}.npy").exists()]
        print(f"{split}: {len(dataset)} clips, {len(todo)} to cache", flush=True)
        start = time.perf_counter()
        for n, index in enumerate(todo, 1):
            sample = dataset[index]
            memory = encode(model, sample["video"], device)
            tmp = out_dir / f"{sample['name']}.tmp.npy"
            np.save(tmp, memory)
            tmp.replace(out_dir / f"{sample['name']}.npy")
            if n == 1 or n % 25 == 0 or n == len(todo):
                rate = (time.perf_counter() - start) / n
                print(f"  {n}/{len(todo)}  {memory.shape} {memory.dtype}  {rate:.1f} s/clip", flush=True)
        info = dict(model="OpenD4RT_32CLIP_9Dataset_NoAUG", autocast="float16",
                    peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
        (out_dir / "cache_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
