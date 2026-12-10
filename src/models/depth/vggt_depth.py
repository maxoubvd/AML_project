import numpy as np
import torch
import torch.nn.functional as F

from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from .base import DepthEstimator


class VGGTDepth(DepthEstimator):
    name = "vggt"

    def __init__(self, device=None, window=8, overlap=2):
        if not 1 <= overlap < window:
            raise ValueError("Require 1 <= overlap < window")

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.window = window
        self.overlap = overlap
        self.model = None

    def _load_model(self):
        if self.model is None:
            self.model = VGGT.from_pretrained(
                "facebook/VGGT-1B"
            ).to(self.device).eval()

    @torch.inference_mode()
    def _predict(self, video):
        _, h, w, _ = video.shape

        scale = 518 / max(h, w)
        nh = max(14, round(h * scale / 14) * 14)
        nw = max(14, round(w * scale / 14) * 14)

        images = torch.from_numpy(video).permute(0, 3, 1, 2)
        images = images.float().to(self.device) / 255.0

        images = F.interpolate(
            images, size=(nh, nw),
            mode="bilinear", align_corners=False
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=str(self.device).startswith("cuda")
        ):
            pred = self.model(images)

        extr, intr = pose_encoding_to_extri_intri(
            pred["pose_enc"].float(), (nh, nw)
        )

        depth = pred["depth"][0, ..., 0].float()

        depth = F.interpolate(
            depth[:, None], size=(h, w),
            mode="bilinear", align_corners=False
        )[:, 0].cpu().numpy()

        k = intr[0].cpu().numpy()

        intrinsics = np.stack([
            k[:, 0, 0] * w / nw,
            k[:, 1, 1] * h / nh,
            k[:, 0, 2] * w / nw,
            k[:, 1, 2] * h / nh
        ], axis=-1)

        poses = np.tile(np.eye(4), (len(video), 1, 1))
        poses[:, :3, :] = extr[0].cpu().numpy()
        poses = np.linalg.inv(poses)

        return depth, intrinsics, poses

    def estimate(self, video):
        self._load_model()

        depths, intrinsics, poses = [], [], []
        step = self.window - self.overlap

        for start in range(0, len(video), step):
            end = min(start + self.window, len(video))
            d, k, p = self._predict(video[start:end])

            skip = 0

            if depths:
                skip = min(self.overlap, len(d))

                old = np.concatenate(depths)[-skip:]
                new = d[:skip]

                valid = (
                    np.isfinite(old) & np.isfinite(new)
                    & (old > 0) & (new > 0)
                )

                if not valid.any():
                    raise ValueError("Invalid overlap depth")

                scale = np.median(old[valid] / new[valid])

                d *= scale
                p[:, :3, 3] *= scale

                anchor = np.concatenate(poses)[-skip]
                transform = anchor @ np.linalg.inv(p[0])
                p = transform @ p

            depths.append(d[skip:])
            intrinsics.append(k[skip:])
            poses.append(p[skip:])

            if end == len(video):
                break

        poses = np.concatenate(poses)
        poses = np.linalg.inv(poses[0]) @ poses

        return {
            "depth": np.concatenate(depths),
            "intrinsics": np.concatenate(intrinsics),
            "cam_to_world": poses
        }