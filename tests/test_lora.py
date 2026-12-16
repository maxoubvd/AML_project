"""LoRA parametrization checks on a small stand-in for D4RT's decoder block (CPU)."""
import torch
from torch import nn

from src.models.lora import LoRA, add_lora, trainable_state_dict


class Block(nn.Module):
    """Same layer types as D4RT's CrossAttentionBlock, without normalisation."""

    def __init__(self, dim=16, heads=2):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Dropout(0.0), nn.Linear(32, dim))

    def forward(self, q, kv):
        x = q + self.cross_attn(q, kv, kv, need_weights=False)[0]
        return x + self.ff(x)


def make_block():
    torch.manual_seed(0)
    block = Block().eval()
    block.requires_grad_(False)
    return block


def attach(block, rank=4):
    return [
        add_lora(block.cross_attn, "in_proj_weight", rank, rank, groups=3),
        add_lora(block.cross_attn.out_proj, "weight", rank, rank),
        add_lora(block.ff[0], "weight", rank, rank),
        add_lora(block.ff[3], "weight", rank, rank),
    ]


def test_zero_init_keeps_the_output():
    block = make_block()
    q, kv = torch.randn(1, 5, 16), torch.randn(1, 7, 16)
    before = block(q, kv)
    attach(block)
    assert torch.equal(block(q, kv), before)


def test_update_reaches_multihead_attention():
    block = make_block()
    q, kv = torch.randn(1, 5, 16), torch.randn(1, 7, 16)
    before = block(q, kv)
    lora = attach(block)[0]
    with torch.no_grad():
        lora.B.normal_()
    assert not torch.allclose(block(q, kv), before)


def test_effective_weight_and_grouping():
    lora = LoRA(out_features=12, in_features=5, rank=2, alpha=4, groups=3)
    with torch.no_grad():
        lora.B.normal_()
    weight = torch.randn(12, 5)
    expected = weight + 2.0 * torch.cat([lora.B[g] @ lora.A[g] for g in range(3)])
    assert torch.allclose(lora(weight), expected)


def test_only_lora_factors_are_trained():
    block = make_block()
    attach(block)
    q, kv = torch.randn(1, 5, 16), torch.randn(1, 7, 16)
    block(q, kv).sum().backward()
    trained = trainable_state_dict(block)
    assert trained and all(k.endswith((".A", ".B")) for k in trained)
    frozen = [p for n, p in block.named_parameters() if not n.endswith((".A", ".B"))]
    assert all(p.grad is None for p in frozen)
