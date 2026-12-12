import cv2
import numpy as np
import torch

from .base import DepthEstimator


class DepthAnything(DepthEstimator):
    name = "depth_anything"

    def __init__(self, device=None, window=8, overlap=2):
        if not 1 <= overlap < window:
            raise ValueError("Invalid window or overlap")

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.window = window
        self.overlap = overlap
        self.model = None

    def _load_model(self):
        if self.model is None:
            from depth_anything_3.api import DepthAnything3

            self.model = DepthAnything3.from_pretrained(
                "depth-anything/DA3-SMALL"
            ).to(self.device).eval()

    @torch.inference_mode()
    def _predict(self, video):
        _, h, w, _ = video.shape

        prediction = self.model.inference(
            image=list(video),
            process_res=504,
            process_res_method="upper_bound_resize"
        )

        d = prediction.depth
        dh, dw = d.shape[1:]

        depth = np.stack([
            cv2.resize(frame, (w, h))
            for frame in d
        ])

        k = prediction.intrinsics

        intrinsics = np.stack([
            k[:, 0, 0] * w / dw,
            k[:, 1, 1] * h / dh,
            k[:, 0, 2] * w / dw,
            k[:, 1, 2] * h / dh
        ], axis=-1)

        poses = np.tile(np.eye(4), (len(video), 1, 1))
        poses[:, :3, :] = prediction.extrinsics[:, :3, :]
        poses = np.linalg.inv(poses)

        return depth, intrinsics, poses

    def estimate(self, video):
        self._load_model()

        depth, intrinsics, poses = [], [], []
        step = self.window - self.overlap

        for start in range(0, len(video), step):
            end = min(start + self.window, len(video))

            d, k, p = self._predict(video[start:end])
            skip = 0

            if depth:
                skip = self.overlap
                old = depth[-1][-skip:]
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

                anchor = poses[-1][-skip]
                p = anchor @ np.linalg.inv(p[0]) @ p

            depth.append(d[skip:])
            intrinsics.append(k[skip:])
            poses.append(p[skip:])

            if end == len(video):
                break

        poses = np.concatenate(poses)
        poses = np.linalg.inv(poses[0]) @ poses

        return {
            "depth": np.concatenate(depth),
            "intrinsics": np.concatenate(intrinsics),
            "cam_to_world": poses
        }