"""Fine-tuning pieces for the Step 4 extension: D4RT decoder for 2D tracking.

Shared by the training script (``scripts/train_d4rt_lora.py``) and the
evaluation tracker (``src/tracking/d4rt_lora.py``):

- ``make_trainable``: which parameters are trained. ``heads`` trains only the
  2D (``uv_head``) and visibility heads, two linear layers on top of the
  decoder output. ``lora`` also attaches LoRA adapters to every attention and
  MLP weight of the 8 decoder blocks (``src/models/lora.py``). Everything else
  stays frozen: the encoder (never run, its output is cached), the query
  embedder, the decoder weights and the 3D, displacement, normal and confidence
  heads.
- ``sample_queries``: D4RT queries ``(u, v, t_src, t_tgt, t_cam = t_tgt)`` drawn
  from the GT tracks of one clip, with their 2D and visibility targets.
- ``loss_2d``: the two terms of Open-D4RT's own loss that concern 2D tracking
  (``src/losses/d4rt_loss.py`` in Open-D4RT): L1 on the normalised 2D position,
  counted only where the target is inside the image (also when it is
  occluded), and binary cross-entropy on visibility, counted everywhere. The
  training config of Open-D4RT weights them 0.1 and 0.1, so the default ratio
  here is 1 : 1.
- ``save_finetuned`` / ``load_finetuned``: only the trained tensors are saved
  (11 MB for rank 16), with the settings needed to rebuild the model.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

from src.models.lora import add_lora_to_d4rt_decoder, trainable_state_dict

MODES = ("heads", "lora")
TRAINED_HEADS = ("uv_head", "visibility_head")


def make_trainable(model, mode, rank=8, alpha=None):
    """Freeze the model, then unfreeze the parts trained in ``mode``. Returns the trained parameters."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    model.requires_grad_(False)
    if mode == "lora":
        # New LoRA factors are created with requires_grad=True.
        add_lora_to_d4rt_decoder(model, rank=rank, alpha=alpha)
    for name in TRAINED_HEADS:
        getattr(model.heads, name).requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def save_finetuned(model, path, mode, rank, alpha, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, "rank": rank, "alpha": alpha,
               "state": trainable_state_dict(model), "extra": extra or {}}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_finetuned(model, path, merge=True):
    """Apply a checkpoint written by ``save_finetuned`` to a stock D4RT model.

    With ``merge=True`` the LoRA update is folded into the decoder weights
    (W <- W + scale * B A), so inference runs at the stock speed.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    make_trainable(model, payload["mode"], payload["rank"], payload["alpha"])
    state = payload["state"]
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise RuntimeError(f"{path}: trained tensors do not match the model "
                           f"(missing {sorted(expected - set(state))[:3]}, unexpected {sorted(set(state) - expected)[:3]})")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value.to(params[name].device, params[name].dtype))
    if merge:
        for module in list(model.modules()):
            if parametrize.is_parametrized(module):
                for name in list(module.parametrizations.keys()):
                    parametrize.remove_parametrizations(module, name, leave_parametrized=True)
    model.requires_grad_(False)
    return payload


def sample_queries(uv, visible, count, rng):
    """Draw ``count`` training queries from one clip's GT tracks.

    ``uv`` is (N, T, 2) normalised by (W - 1, H - 1), ``visible`` is (N, T).
    The source point is a frame where the track is visible and inside the
    image, since D4RT reads a 9x9 RGB patch around it. The target frame is
    uniform over the clip, and ``t_cam = t_tgt``: the 2D output is then the
    position in the target frame, as at evaluation.
    """
    inside = ((uv >= 0.0) & (uv <= 1.0)).all(axis=-1)
    track, t_src = np.nonzero(visible & inside)
    pick = rng.choice(len(track), size=count, replace=len(track) < count)
    track, t_src = track[pick], t_src[pick]
    t_tgt = rng.integers(0, uv.shape[1], size=count)
    return {
        "u": uv[track, t_src, 0].astype(np.float32),
        "v": uv[track, t_src, 1].astype(np.float32),
        "t_src": t_src.astype(np.int64),
        "t_tgt": t_tgt.astype(np.int64),
        "target_uv": uv[track, t_tgt].astype(np.float32),
        "mask_uv": inside[track, t_tgt],
        "target_vis": (visible[track, t_tgt] & inside[track, t_tgt]).astype(np.float32),
    }


def loss_2d(outputs, batch, vis_weight=1.0):
    """L1 on ``uv_2d`` where the target is in the image, plus ``vis_weight`` x BCE on visibility."""
    mask = batch["mask_uv"].float()
    l1 = (outputs["uv_2d"].float() - batch["target_uv"]).abs().mean(dim=-1)
    uv_loss = (l1 * mask).sum() / mask.sum().clamp_min(1.0)
    vis_loss = F.binary_cross_entropy_with_logits(outputs["visibility"].float(), batch["target_vis"])
    return uv_loss + vis_weight * vis_loss, {"uv_l1": uv_loss.detach(), "vis_bce": vis_loss.detach()}


def query_dict(batch):
    """The D4RT query of a batch from ``sample_queries`` (t_cam = t_tgt)."""
    return {"u": batch["u"], "v": batch["v"], "t_src": batch["t_src"],
            "t_tgt": batch["t_tgt"], "t_cam": batch["t_tgt"]}
