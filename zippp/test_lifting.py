
import numpy as np

from src.tracking.lifting import *


def test_exact_lifting_round_trip():
    # Image dimensions and camera intrinsics
    T, H, W = 2, 100, 100
    fx, fy, cx, cy = 80.0, 80.0, 50.0, 50.0

    intrinsics = np.tile(
        np.array([fx, fy, cx, cy]),
        (T, 1)
    )

    # Ground-truth 3D points: (T, N, 3)
    gt_3d = np.array([
        [[0.0, 0.0, 4.0],
         [1.0, 0.5, 5.0],
         [-1.0, 0.5, 4.0]],

        [[0.2, 0.0, 4.0],
         [1.2, 0.5, 5.0],
         [-0.8, 0.5, 4.0]]
    ], dtype=np.float32)

    # Project 3D points into image coordinates
    tracks_2d = np.empty((T, 3, 2), dtype=np.float32)

    tracks_2d[:, :, 0] = (
        fx * gt_3d[:, :, 0] / gt_3d[:, :, 2] + cx
    )
    tracks_2d[:, :, 1] = (
        fy * gt_3d[:, :, 1] / gt_3d[:, :, 2] + cy
    )

    # Every point is visible
    visible = np.ones((T, 3), dtype=bool)

    # Create depth maps
    depth = np.full((T, H, W), np.nan, dtype=np.float32)

    for t in range(T):
        for n in range(3):
            u, v = tracks_2d[t, n]

            x0 = int(np.floor(u))
            y0 = int(np.floor(v))
            x1 = x0 + 1
            y1 = y0 + 1

            z = gt_3d[t, n, 2]

            # Set all four neighboring pixels to the exact GT depth.
            depth[t, y0:y1+1, x0:x1+1] = z

    # Lift the 2D tracks back into 3D
    reconstructed = lift_tracks(
        tracks_2d,
        visible,
        depth,
        intrinsics
    )

    np.testing.assert_allclose(
        reconstructed,
        gt_3d,
        rtol=1e-5,
        atol=1e-5
    )


def test_lift_tracks_bilinear_interpolation():
    """
    Test that lift_tracks() correctly interpolates depth at subpixel
    coordinates before converting the 2D point into 3D.

    The point is located halfway between four pixels, so its depth
    should be the average of the four neighboring depth values.
    """

    # We create a video containing one frame and one tracked point.
    # The point is at (u=10.5, v=20.5), exactly at the center
    # of the four neighboring pixels.
    tracks_2d = np.array([[[10.5, 20.5]]], dtype=np.float32)

    # The point is visible, meaning we can use the depth at its position.
    visible = np.array([[True]])

    # Create a depth map filled with NaN.
    # We only define the four pixels surrounding our test point.
    depth = np.full((1, 100, 100), np.nan, dtype=np.float32)

    # Assign different depths to the four neighboring pixels:
    #
    #          x=10    x=11
    # y=20      2       4
    # y=21      6       8
    #
    # Since our point is exactly in the middle, each pixel
    # contributes equally to the bilinear interpolation.
    depth[0, 20, 10] = 2.0
    depth[0, 20, 11] = 4.0
    depth[0, 21, 10] = 6.0
    depth[0, 21, 11] = 8.0

    # Camera intrinsics: fx, fy, cx, cy.
    # The focal lengths are 10, and the principal point is (10, 20).
    intrinsics = np.array([[10.0, 10.0, 10.0, 20.0]])

    # Run the function we want to test:
    # 1. Interpolate the depth at (10.5, 20.5).
    # 2. Back-project the 2D point into 3D camera coordinates.
    result = lift_tracks(tracks_2d, visible, depth, intrinsics)

    # Expected interpolated depth:
    # Z = (2 + 4 + 6 + 8) / 4 = 5.
    #
    # Back-projection:
    # X = (10.5 - 10) / 10 * 5 = 0.25
    # Y = (20.5 - 20) / 10 * 5 = 0.25
    #
    # Therefore, the expected 3D point is (0.25, 0.25, 5).
    expected = np.array([[[0.25, 0.25, 5.0]]])

    # Check that the computed 3D point matches the expected result.
    # atol allows tiny floating-point numerical differences.
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_lift_tracks_occlusion():
    """
    Test that lift_tracks() preserves the last valid depth during
    occlusion, and updates it when the point becomes visible again.
    """

    # Three frames, one tracked point.
    # The point moves horizontally across the image.
    tracks_2d = np.array([
        [[10.0, 20.0]],  # Frame 0
        [[11.0, 20.0]],  # Frame 1
        [[12.0, 20.0]],  # Frame 2
    ], dtype=np.float32)

    # The point is visible in frames 0 and 2, but occluded in frame 1.
    visible = np.array([
        [True],
        [False],
        [True],
    ])

    # Create one depth map per frame.
    depth = np.full((3, 100, 100), np.nan, dtype=np.float32)

    
    # Frame 0: the point is visible and has a depth of 5.
    # Populate all four neighboring pixels because bilinear
    # interpolation reads all four, even at integer coordinates.
    depth[0, 20:22, 10:12] = 5.0

    # Frame 1: the point is occluded.
    # The depth map reports 2, corresponding to the occluding object.
    # The function must ignore this depth because visible=False.
    depth[1, 20:22, 11:13] = 2.0

    # Frame 2: the point becomes visible again, now at depth 7.
    depth[2, 20:22, 12:14] = 7.0


    # Camera intrinsics: fx, fy, cx, cy.
    intrinsics = np.array([
        [10.0, 10.0, 10.0, 20.0],
        [10.0, 10.0, 10.0, 20.0],
        [10.0, 10.0, 10.0, 20.0],
    ])

    # Lift the 2D tracks into 3D.
    result = lift_tracks(tracks_2d, visible, depth, intrinsics)

    # Expected behavior:
    # Frame 0: use depth 5.
    # Frame 1: reuse depth 5, ignoring the occluder's depth of 2.
    # Frame 2: update the depth to 7.
    expected_depths = np.array([5.0, 5.0, 7.0])

    np.testing.assert_allclose(
        result[:, 0, 2],
        expected_depths,
        atol=1e-6
    )


def test_camera_world_transform_round_trip():
    """
    Test that camera_to_world() and world_to_camera() are inverse
    transformations.

    We transform points from camera coordinates to world coordinates,
    then back to camera coordinates. The original points must be recovered.
    """

    # Two 3D points expressed in the camera coordinate system.
    # Shape: (T=1, N=2, 3).
    tracks_camera = np.array([
        [
            [1.0, 0.0, 2.0],
            [0.0, 1.0, 3.0],
        ]
    ], dtype=np.float32)

    # Define a 90-degree rotation around the Z axis.
    # This rotates the X and Y coordinates:
    # (1, 0, 2) becomes (0, 1, 2).
    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
    ])

    # Define a translation of the camera in world coordinates.
    translation = np.array([1.0, 2.0, 3.0])

    # Build the camera-to-world homogeneous transformation matrix.
    # The upper-left 3x3 block contains the rotation.
    # The last column contains the translation.
    cam_to_world = np.eye(4)[None, :, :]
    cam_to_world[0, :3, :3] = rotation
    cam_to_world[0, :3, 3] = translation

    # Transform the points from camera coordinates into world coordinates.
    tracks_world = camera_to_world(tracks_camera, cam_to_world)

    # Apply the inverse transformation to recover camera coordinates.
    recovered_camera = world_to_camera(tracks_world, cam_to_world)

    # The recovered points should match the original camera coordinates.
    np.testing.assert_allclose(
        recovered_camera,
        tracks_camera,
        atol=1e-6
    )
