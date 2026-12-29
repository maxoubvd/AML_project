"""Where the VGGT weights are looked for."""
import pytest

pytest.importorskip("torch")

from src.models.vggt_utils import find_checkpoint


def test_falls_back_to_hugging_face_and_keeps_the_link_name(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    weights.touch()
    monkeypatch.delenv("VGGT_CHECKPOINT", raising=False)
    monkeypatch.setattr("torch.hub.get_dir", lambda: str(tmp_path / "empty"))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name: str(weights))
    assert find_checkpoint() == weights


def test_environment_variable_and_missing_file(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    monkeypatch.setenv("VGGT_CHECKPOINT", str(weights))
    with pytest.raises(FileNotFoundError, match="VGGT weights missing"):
        find_checkpoint()
    weights.touch()
    assert find_checkpoint() == weights
