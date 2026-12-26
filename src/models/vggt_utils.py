"""Shared stock VGGT loading and RGB preprocessing (no tracker or CLI dependencies)."""
from pathlib import Path
import tempfile

from PIL import Image


def configure_device(requested=None):
    import torch

    if requested is None or requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"

    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        amp_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")
        amp_dtype = None
    elif device.type == "cpu":
        amp_dtype = None
    else:
        raise ValueError(f"Unsupported VGGT device: {device}")

    return device, amp_dtype



def load_memory_efficient(model_class, checkpoint, device):
    """Load memory-mapped Safetensors weights into a meta-initialized model."""
    import torch
    from torch.overrides import TorchFunctionMode
    from safetensors.torch import load_file

    class ConstructorScalars(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is torch.linspace and "device" not in kwargs:
                kwargs["device"] = "cpu"
            return func(*args, **kwargs)

    with torch.device("meta"), ConstructorScalars():
        model = model_class()

    if not all(p.is_meta for p in model.parameters()):
        raise RuntimeError("VGGT meta initialization failed.")

    state = load_file(
        str(checkpoint),
        device="cpu",
        backend="mmap",
    )
    model.load_state_dict(state, strict=True, assign=True)
    del state

    remaining = [
        name for name, tensor in
        list(model.named_parameters()) + list(model.named_buffers())
        if tensor.is_meta
    ]
    if remaining:
        raise RuntimeError(f"Uninitialized meta tensors: {remaining}")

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
