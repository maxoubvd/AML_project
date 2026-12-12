
from abc import ABC, abstractmethod

import numpy as np


class DepthEstimator(ABC):
    """
    Abstract interface for depth and camera estimation models.

    Every estimator must return depth maps, camera intrinsics,
    and camera-to-world transformations for a video.
    """

    name: str

    @abstractmethod
    def estimate(self, video: np.ndarray) -> dict:
        """
        Estimate depth and camera parameters for a video.

        Args:
            video: RGB video with shape (T, H, W, 3).

        Returns:
            A dictionary containing:
                depth:       (T, H, W)
                intrinsics:  (T, 4), ordered as (fx, fy, cx, cy)
                cam_to_world: (T, 4, 4)

            Convention:
                cam_to_world[0] must be the identity matrix.
        """
        pass
