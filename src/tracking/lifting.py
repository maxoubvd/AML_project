import numpy as np


def lift_tracks(tracks_2d, visible, depth, intrinsics):
    """
    Lift 2D tracks using bilinear depth sampling.
    During occlusion, hold the last valid visible depth.
    Before the first valid observation, return NaN.
    """
    t, n, _ = tracks_2d.shape
    _, h, w = depth.shape

    tracks_3d = np.zeros((t, n, 3), dtype=np.float32)
    last_depth = np.full(n, np.nan)

    for i in range(t):
        u, v = tracks_2d[i].T

        finite = np.isfinite(u) & np.isfinite(v)

        x = np.clip(np.where(finite, u, 0), 0, w - 1)
        y = np.clip(np.where(finite, v, 0), 0, h - 1)

        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)

        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)

        dx = x - x0
        dy = y - y0

        z = (
            depth[i, y0, x0] * (1 - dx) * (1 - dy)
            + depth[i, y0, x1] * dx * (1 - dy)
            + depth[i, y1, x0] * (1 - dx) * dy
            + depth[i, y1, x1] * dx * dy
        )

        valid = (
            visible[i] & finite
            & np.isfinite(z) & (z > 0)
            & (u >= 0) & (u <= w - 1)
            & (v >= 0) & (v <= h - 1)
        )

        last_depth[valid] = z[valid]
        z = last_depth.copy()

        fx, fy, cx, cy = intrinsics[i]

        tracks_3d[i, :, 0] = (u - cx) * z / fx
        tracks_3d[i, :, 1] = (v - cy) * z / fy
        tracks_3d[i, :, 2] = z

        tracks_3d[i, ~finite] = np.nan

    return tracks_3d


def camera_to_world(tracks, cam_to_world):
    r = cam_to_world[:, :3, :3]
    t = cam_to_world[:, :3, 3]

    return tracks @ r.transpose(0, 2, 1) + t[:, None, :]


def world_to_camera(tracks, cam_to_world):
    r = cam_to_world[:, :3, :3]
    t = cam_to_world[:, :3, 3]

    return (tracks - t[:, None, :]) @ r