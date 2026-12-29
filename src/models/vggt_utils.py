"""Shared stock VGGT loading and RGB preprocessing (no tracker or CLI dependencies)."""
import os
from pathlib import Path
import tempfile

from PIL import Image

HF_MODEL = 'facebook/VGGT-1B'


def configure_device(requested):
    import torch
    if requested == "cpu":
        return torch.device("cpu"), None
    if requested != "cuda":
        raise ValueError("Device must be cpu or cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Choose --device cpu explicitly or use a CUDA-enabled environment.")
    return torch.device("cuda"), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def find_checkpoint(checkpoint=None):
    """Weights file: argument, VGGT_CHECKPOINT, torch hub cache, then Hugging Face.

    The Hugging Face file is the one ``src/models/depth/vggt_depth.py`` uses
    (downloaded once, then cached).
    """
    import torch

    checkpoint = checkpoint or os.getenv('VGGT_CHECKPOINT')
    if checkpoint is None:
        checkpoint = Path(torch.hub.get_dir()) / 'checkpoints/model.pt'
        if not checkpoint.is_file():
            from huggingface_hub import hf_hub_download
            checkpoint = hf_hub_download(HF_MODEL, 'model.safetensors')
    # Not resolve(): Hugging Face cache links point to files without a suffix.
    checkpoint = Path(checkpoint).expanduser().absolute()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'VGGT weights missing at {checkpoint}; set VGGT_CHECKPOINT or pass checkpoint=PATH.')
    return checkpoint


def load_memory_efficient(model_class, checkpoint, device):
    """No full random CPU model and no second deserialized anonymous weight copy.

    VGGT's DINO constructor reads a tiny linspace schedule with .item(). Keep
    that schedule on CPU while parameter allocations use meta. This scoped,
    thread-local TorchFunctionMode does not patch torch globally or modify VGGT.
    Nonpersistent normalization constants in the local VGGT checkout are real
    CPU buffers; fail clearly if another checkout leaves unresolved meta tensors.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    class ConstructorScalars(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is torch.linspace and "device" not in kwargs:
                kwargs["device"] = "cpu"
            return func(*args, **kwargs)

    with torch.device("meta"), ConstructorScalars():
        model = model_class()
    if not all(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("This model did not support empty parameter initialization; refusing a memory-heavy fallback.")
    if Path(checkpoint).suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(checkpoint)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    remaining = [name for name, tensor in list(model.named_parameters()) + list(model.named_buffers()) if tensor.is_meta]
    if remaining:
        raise RuntimeError(f"Uninitialized meta tensors in this VGGT version: {remaining}")
    return model.to(device=device, dtype=torch.float32).eval()


def preprocess_frames(frames, preprocess):
    """Apply VGGT's native RGB preprocessing and return its coordinate transform."""
    h, w = frames.shape[1:3]
    resized_w = 518
    resized_h = round(h * (resized_w / w) / 14) * 14
    if resized_h < 14:
        raise ValueError("Image aspect ratio is too extreme for native VGGT preprocessing.")
    crop_top = max(0, (resized_h - 518) // 2)
    output_h = min(resized_h, 518)
    with tempfile.TemporaryDirectory(prefix="vggt_selected_") as tmp:
        paths = []
        for i, frame in enumerate(frames):
            path = Path(tmp) / f"{i:06}.png"
            Image.fromarray(frame).save(path)
            paths.append(str(path))
        images = preprocess(paths, mode="crop")
    if tuple(images.shape) != (len(frames), 3, output_h, resized_w):
        raise RuntimeError("VGGT preprocessing differs from the expected crop transform; do not use mismatched annotation coordinates.")
    transform = dict(source_hw=[h, w], resized_hw=[resized_h, resized_w], input_hw=[output_h, resized_w],
                     crop_top=crop_top, mode="crop")
    return images, transform
