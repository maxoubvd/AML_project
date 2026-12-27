"""Resumable D4RT loop, checked against a fake Open-D4RT (no weights, no GPU)."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.tracking.d4rt_long_video import infer_long_video


class FakeOpenD4RT:
    """Clips of 3 frames; the output encodes the frames, source and point it was asked for."""

    def __init__(self, fail_after=None):
        self.encoded = 0
        self.fail_after = fail_after

    def _model_clip_frames(self, model):
        return 3

    def _make_anchor_clip_indices(self, num_frames, clip_frames, target_idx, source_idx):
        clip = np.unique([source_idx, max(target_idx - 1, 0), target_idx])
        # Open-D4RT repeats frame 0 in the clip of source 0, target 0.
        return np.concatenate([[0], clip]) if source_idx == target_idx == 0 else clip

    def _encode_model_memory(self, model, video_b, aspect_b):
        if self.encoded == self.fail_after:
            raise KeyboardInterrupt
        self.encoded += 1
        return video_b[0, :, 0, 0, 0] * 255  # frame values, equal to the global frame index

    def _build_query_for_targets(self, **query):
        assert np.array_equal(query["t_tgt"], query["t_cam"])
        self.positions = getattr(self, "positions", []) + [(int(query["t_src"][0]), int(query["t_tgt"][0]))]
        return SimpleNamespace(**query)

    def _run_model_for_queries(self, model, video_b, aspect_b, query, chunk_size, memory_b):
        target = memory_b[torch.as_tensor(query.t_tgt)]
        source = memory_b[torch.as_tensor(query.t_src)]
        u = torch.as_tensor(query.query_uv_norm[:, 0])
        return {"xyz_3d": torch.stack([target, source, u], 1), "uv_2d": torch.stack([target, u], 1),
                "visibility": target - source}


def _run(impl, cache_dir, uv_shift=0.0, save_every=2):
    video = np.zeros((6, 2, 2, 3), np.uint8) + np.arange(6, dtype=np.uint8)[:, None, None, None]
    uv = np.array([[0.1, 0], [0.2, 0], [0.3, 0]], np.float32) + np.float32(uv_shift)
    with nullcontext():
        return infer_long_video(impl, torch.nn.Linear(1, 1), video, 1.0, uv, [4, 0, 4], 8,
                                "weights", cache_dir, save_every=save_every)


def test_every_query_gets_its_own_source_at_every_target(tmp_path):
    result = _run(FakeOpenD4RT(), tmp_path)
    xyz = result["tracks_xyz_local"]
    assert np.allclose(xyz[..., 0], np.arange(6))
    assert np.allclose(xyz[..., 1], np.array([4, 0, 4])[:, None])
    assert np.allclose(xyz[..., 2], np.array([0.1, 0.2, 0.3])[:, None])
    assert np.array_equal(result["tracks_visibility"][0], np.arange(6) > 4)


def test_repeated_frame_uses_its_first_position(tmp_path):
    impl = FakeOpenD4RT()
    _run(impl, tmp_path)
    assert impl.positions[0] == (0, 0)


def test_interrupted_run_resumes_and_matches(tmp_path):
    whole = FakeOpenD4RT()
    expected = _run(whole, tmp_path / "whole")
    with pytest.raises(KeyboardInterrupt):
        _run(FakeOpenD4RT(fail_after=5), tmp_path / "cut")
    resumed = FakeOpenD4RT()
    result = _run(resumed, tmp_path / "cut")
    assert resumed.encoded == whole.encoded - 4  # 5 clips done, 4 of them saved
    for name in expected:
        np.testing.assert_array_equal(result[name], expected[name])

    again = FakeOpenD4RT()
    _run(again, tmp_path / "cut")
    assert again.encoded == 0


def test_other_queries_do_not_reuse_the_result(tmp_path):
    _run(FakeOpenD4RT(), tmp_path)
    other = FakeOpenD4RT()
    _run(other, tmp_path, uv_shift=0.5)
    assert other.encoded > 0
