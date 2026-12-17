"""Checks for the Step 4 fine-tuning pieces on a small stand-in for D4RT (CPU)."""
import numpy as np
import torch
from torch import nn

from src.models.d4rt_finetune import load_finetuned, loss_2d, make_trainable, sample_queries, save_finetuned


class Block(nn.Module):
    """Same layer names as D4RT's CrossAttentionBlock."""

    def __init__(self, dim=16, heads=2):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Dropout(0.0), nn.Linear(32, dim))

    def forward(self, q, kv):
        x = q + self.cross_attn(q, kv, kv, need_weights=False)[0]
        return x + self.ff(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])


class Heads(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.xyz_head = nn.Linear(dim, 3)
        self.uv_head = nn.Linear(dim, 2)
        self.visibility_head = nn.Linear(dim, 1)


class TinyD4RT(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Decoder()
        self.heads = Heads()

    def forward(self, q, kv):
        for block in self.decoder.blocks:
            q = block(q, kv)
        return {"uv_2d": self.heads.uv_head(q), "visibility": self.heads.visibility_head(q).squeeze(-1),
                "xyz_3d": self.heads.xyz_head(q)}


def fresh_model():
    torch.manual_seed(0)
    return TinyD4RT().eval()


def test_heads_mode_trains_only_the_2d_heads():
    model = fresh_model()
    make_trainable(model, "heads")
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained == {"heads.uv_head.weight", "heads.uv_head.bias",
                       "heads.visibility_head.weight", "heads.visibility_head.bias"}


def test_lora_checkpoint_round_trip_with_merge(tmp_path):
    q, kv = torch.randn(1, 5, 16), torch.randn(1, 7, 16)
    model = fresh_model()
    params = make_trainable(model, "lora", rank=4)
    optimizer = torch.optim.SGD(params, lr=0.1)
    for _ in range(3):
        out = model(q, kv)
        (out["uv_2d"].sum() + out["visibility"].sum()).backward()
        optimizer.step()
        optimizer.zero_grad()
    expected = model(q, kv)
    path = tmp_path / "run.pt"
    save_finetuned(model, path, "lora", 4, 4)

    restored = fresh_model()
    load_finetuned(restored, path, merge=True)
    got = restored(q, kv)
    assert torch.allclose(got["uv_2d"], expected["uv_2d"], atol=1e-5)
    assert torch.allclose(got["visibility"], expected["visibility"], atol=1e-5)
    # The 3D head is never trained.
    assert torch.equal(restored.heads.xyz_head.weight, fresh_model().heads.xyz_head.weight)
    assert not any(p.requires_grad for p in restored.parameters())


def test_sample_queries_targets():
    rng = np.random.default_rng(0)
    uv = rng.uniform(0, 1, size=(4, 6, 2)).astype(np.float32)
    uv[0, 3] = [1.2, 0.5]           # off-screen at frame 3
    visible = np.ones((4, 6), bool)
    visible[0, 3] = False
    visible[1, :] = False           # never visible: never a source
    visible[1, 0] = True
    q = sample_queries(uv, visible, 500, rng)
    sources = uv[:, :, 0][visible]  # every source point is a visible, in-image GT point
    assert np.isin(q["u"], sources).all()
    off = (q["target_uv"] > 1).any(-1)
    assert off.any() and not q["mask_uv"][off].any() and (q["target_vis"][off] == 0).all()


def test_loss_ignores_off_screen_positions():
    outputs = {"uv_2d": torch.zeros(1, 2, 2), "visibility": torch.zeros(1, 2)}
    batch = {"target_uv": torch.tensor([[[0.5, 0.5], [9.0, 9.0]]]),
             "mask_uv": torch.tensor([[True, False]]),
             "target_vis": torch.tensor([[1.0, 0.0]])}
    loss, parts = loss_2d(outputs, batch, vis_weight=0.0)
    assert torch.isclose(parts["uv_l1"], torch.tensor(0.5))
    assert torch.isclose(loss, torch.tensor(0.5))
    assert torch.isclose(parts["vis_bce"], torch.tensor(np.log(2.0), dtype=torch.float32))
