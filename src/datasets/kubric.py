"""Kubric training clips for the Step 4 extension.

The clips are written by ``scripts/prepare_kubric.py`` from the CoTracker3
Kubric release (see that script for the source and the conventions). Each
``.npz`` holds one clip at the D4RT input size:

- ``video``: (T, H, W, 3) uint8;
- ``uv``: (N, T, 2) float32, normalised by (W - 1, H - 1); off-screen points
  fall outside [0, 1];
- ``visible``: (N, T) bool.

Kubric is used for training only. DAVIS and TAPVid-3D stay evaluation sets.
"""
from pathlib import Path

import numpy as np


class KubricClips:
    """Map-style dataset over ``<root>/<split>/*.npz`` (usable with a torch DataLoader)."""

    def __init__(self, root, split="train"):
        folder = Path(root) / split
        # Only clips of finished sequences: the preparation script writes
        # <sequence>.done after all the clips of that sequence are saved.
        done = {p.stem for p in folder.glob("*.done")}
        self.files = sorted(f for f in folder.glob("*.npz") if f.stem.split("_")[0] in done)
        if not self.files:
            raise FileNotFoundError(f"No Kubric clips in {Path(root) / split}; run scripts.prepare_kubric first.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as data:
            return {
                "name": path.stem,
                "video": data["video"],
                "uv": data["uv"],
                "visible": data["visible"],
            }


class KubricMemoryClips(KubricClips):
    """Kubric clips paired with their cached D4RT encoder output.

    ``memory`` is the (tokens, dim) fp16 array written by
    ``scripts/cache_d4rt_memory.py`` under ``<cache>/<split>/<clip>.npy``.
    Clips without a cached memory are left out.
    """

    def __init__(self, root, cache, split="train"):
        super().__init__(root, split)
        self.cache = Path(cache) / split
        self.files = [f for f in self.files if (self.cache / f"{f.stem}.npy").exists()]
        if not self.files:
            raise FileNotFoundError(f"No cached encoder output in {self.cache}; run scripts.cache_d4rt_memory first.")

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["memory"] = np.load(self.cache / f"{sample['name']}.npy", allow_pickle=False)
        return sample
