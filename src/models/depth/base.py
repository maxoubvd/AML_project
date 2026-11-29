from abc import ABC, abstractmethod


class DepthEstimator(ABC):
    name: str

    @abstractmethod
    def estimate(self, video):
        """
        Return a dictionary containing:
            depth: (T, H, W)
            intrinsics: (T, 4)
            cam_to_world: (T, 4, 4)

        Depth matches the video resolution.
        Intrinsics order: fx, fy, cx, cy.
        First camera pose is identity.
        """
        pass