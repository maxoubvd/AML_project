"""Load Open-D4RT inside the current Python process (Step 4 extension).

The evaluation wrapper ``src/tracking/d4rt.py`` runs Open-D4RT in a subprocess.
Training needs the model in-process, so this module makes Open-D4RT importable
next to our own code and loads the weights without running out of memory.

Two details:

- **Package name.** Open-D4RT's code is also a package called ``src``. Its
  sub-packages (``core``, ``model``, ``eval``, ...) do not clash with ours
  (``datasets``, ``models``, ``tracking``, ...), so we append Open-D4RT's
  ``src`` directory to ``src.__path__``: ``import src.model`` then finds
  Open-D4RT's module. A clash raises an error instead of silently shadowing.
- **Memory.** The released checkpoint is 14 GB (4.65 GB of weights plus the
  optimizer state). ``slim_checkpoint`` writes the weights alone, reading the
  checkpoint with ``mmap`` so it is never fully loaded in RAM. ``load_d4rt``
  builds the model on the ``meta`` device and assigns the memory-mapped weights,
  so the weights exist once in RAM at most, before moving to the GPU. Open-D4RT
  was trained with fp16 autocast; on DAVIS horsejump-high, fp16 autocast
  inference gives AJ 0.2983 against 0.2981 in fp32.
"""
from pathlib import Path
import sys

import torch

import src

REPO_ROOT = Path(__file__).resolve().parents[2]
OPEN_D4RT_ROOT = REPO_ROOT / "third_party" / "Open-d4rt"
CHECKPOINT_DIR = OPEN_D4RT_ROOT / "checkpoints" / "OpenD4RT_32CLIP_9Dataset_NoAUG"
CONFIG = CHECKPOINT_DIR / "model.yaml"
FULL_CHECKPOINT = CHECKPOINT_DIR / "opend4rt.ckpt"
WEIGHTS = CHECKPOINT_DIR / "opend4rt_weights.pt"


def attach_open_d4rt(root=OPEN_D4RT_ROOT):
    """Make Open-D4RT's ``src.*`` modules importable alongside ours."""
    root = Path(root).resolve()
    theirs = root / "src"
    if not (theirs / "model" / "d4rt.py").is_file():
        raise FileNotFoundError(f"Open-D4RT not found at {root}; clone it into third_party/Open-d4rt.")
    if str(theirs) in src.__path__:
        return
    ours = {p.name for d in src.__path__ for p in Path(d).iterdir() if not p.name.startswith("_")}
    clash = ours & {p.name for p in theirs.iterdir() if not p.name.startswith("_")}
    if clash:
        raise RuntimeError(f"Open-D4RT and this repo both define src.{sorted(clash)}")
    src.__path__.append(str(theirs))
    if str(root) not in sys.path:
        sys.path.append(str(root))


def slim_checkpoint(full=FULL_CHECKPOINT, out=WEIGHTS):
    """Write only the model weights of the released checkpoint (memory-mapped read)."""
    payload = torch.load(full, map_location="cpu", mmap=True, weights_only=False)
    torch.save({"model": dict(payload["model"])}, out)
    return out


def load_d4rt(weights=WEIGHTS, config=CONFIG, device="cuda", with_encoder=True):
    """Return the frozen Open-D4RT model in eval mode on ``device``.

    ``with_encoder=False`` drops the ViT-g encoder (about 4 GB in fp32) before
    moving to the GPU. Training reads the cached encoder output, so it only
    needs the query embedder, the decoder and the heads; ``encode_video`` is
    then unavailable.
    """
    attach_open_d4rt()
    from src.core import load_yaml_config
    from src.model import build_model

    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"{weights} missing. Create it once with "
            "`python -c \"from src.models.d4rt_inprocess import slim_checkpoint; slim_checkpoint()\"`.")
    cfg = load_yaml_config(str(config))
    with torch.device("meta"):
        model = build_model(cfg["model"])
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)["model"]
    result = model.load_state_dict(state, strict=True, assign=True)
    del result
    # Non-persistent buffer, not stored in the checkpoint: recompute it.
    enc = model.query_embedder.uv_encoder
    enc.frequencies = 2.0 ** torch.arange(enc.num_bands, dtype=torch.float32) * torch.pi
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"Weights missing for {left}")
    if not with_encoder:
        model.encoder = None
    model = model.to(device).eval().requires_grad_(False)
    del state
    return model


def video_tensor(video_uint8, device):
    """(T, H, W, 3) uint8 -> (1, T, 3, H, W) float in [0, 1], as in Open-D4RT's inference."""
    video = torch.as_tensor(video_uint8, device=device)
    return video.permute(0, 3, 1, 2).unsqueeze(0).float() / 255.0
