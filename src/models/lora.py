"""Low-Rank Adaptation (LoRA) written as a weight parametrization (Step 4).

LoRA (Hu et al., 2021) freezes a weight matrix W (out x in) and learns a
low-rank update, so the layer uses

    W' = W + (alpha / r) * B @ A,    A: (r x in),  B: (out x r),  r << min(out, in).

B starts at zero, so W' = W before training and the model is unchanged. Only
A and B are trained: (out + in) * r parameters instead of out * in.

Why a parametrization and not a wrapper around ``nn.Linear``: D4RT's decoder
uses ``nn.MultiheadAttention``, which reads its packed ``in_proj_weight``
(Q, K and V stacked) and ``out_proj.weight`` directly instead of calling
sub-modules. ``torch.nn.utils.parametrize`` replaces the tensor itself, so every
reader sees W', whatever code path uses it. For the packed Q/K/V weight,
``groups=3`` gives each of Q, K and V its own A and B.
"""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LoRA(nn.Module):
    """Parametrization returning ``W + scale * delta`` for a frozen weight W."""

    def __init__(self, out_features, in_features, rank, alpha, groups=1):
        super().__init__()
        if out_features % groups:
            raise ValueError("out_features must be divisible by groups")
        self.groups = groups
        self.scale = alpha / rank
        rows = out_features // groups
        self.A = nn.Parameter(torch.empty(groups, rank, in_features))
        self.B = nn.Parameter(torch.zeros(groups, rows, rank))
        # Same initialisation as the LoRA paper: random A, zero B.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self):
        return torch.cat([b @ a for a, b in zip(self.A, self.B)], dim=0)

    def forward(self, weight):
        return weight + self.scale * self.delta().to(weight.dtype)


def add_lora(module, name, rank, alpha, groups=1):
    """Freeze ``module.<name>`` and attach a LoRA update to it."""
    weight = getattr(module, name)
    weight.requires_grad_(False)
    out_features, in_features = weight.shape
    lora = LoRA(out_features, in_features, rank, alpha, groups).to(weight.device)
    parametrize.register_parametrization(module, name, lora)
    return lora


def add_lora_to_d4rt_decoder(model, rank=8, alpha=None):
    """Attach LoRA to every cross-attention and MLP weight of D4RT's decoder.

    Per block: the packed Q/K/V projection (one A, B per projection), the
    attention output projection, and the two MLP layers. Returns the LoRA
    modules. The rest of the model stays frozen.
    """
    alpha = rank if alpha is None else alpha
    loras = []
    for block in model.decoder.blocks:
        loras.append(add_lora(block.cross_attn, "in_proj_weight", rank, alpha, groups=3))
        loras.append(add_lora(block.cross_attn.out_proj, "weight", rank, alpha))
        loras.append(add_lora(block.ff[0], "weight", rank, alpha))
        loras.append(add_lora(block.ff[3], "weight", rank, alpha))
    return loras


def trainable_state_dict(model):
    """Only the trained tensors (LoRA factors and unfrozen heads), for saving."""
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
