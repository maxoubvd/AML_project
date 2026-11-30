# Q7 – Depth Estimation and 2D-to-3D Lifting

## 1. Implementation

Two depth estimators, VGGT and Depth Anything 3 (DA3-SMALL), were integrated into a common depth estimation interface. Both models provide per-frame depth maps, camera intrinsics, and camera-to-world transformations.

Long videos are processed using overlapping windows of eight frames with two overlapping frames. Depth scales and camera poses are aligned between consecutive windows.

The 2D tracks are lifted into 3D camera coordinates using bilinear depth sampling and perspective back-projection. During occlusion, the last valid visible depth is retained.

Camera-to-world and world-to-camera transformations are also implemented to support subsequent 3D tracking methods.

## 2. Exact Lifting Test

The lifting implementation was validated using synthetic data and six selected real trajectories from two TAPVid-3D sequences.

Ground-truth 3D points were projected into 2D and reconstructed using their ground-truth depth.

All six real trajectory tests achieved:

- 3D-AJ: 1.0
- APD-3D: 1.0
- OA: 1.0

This confirms the mathematical correctness of the lifting operation for the tested points.

## 3. Depth Upper-Bound Evaluation

Ground-truth 2D tracks, visibility, and camera intrinsics were combined with estimated depth to isolate the contribution of depth estimation errors.

| Sequence | Depth estimator | 3D-AJ | APD-3D | OA |
|---|---|---:|---:|---:|
| Apartment | VGGT | 0.1540 | 0.2516 | 0.9999 |
| Juggle | VGGT | 0.1849 | 0.2856 | 0.9989 |
| Mean | VGGT | 0.1694 | 0.2686 | 0.9994 |
| Apartment | Depth Anything 3 | 0.1216 | 0.1991 | 0.9999 |
| Juggle | Depth Anything 3 | 0.0507 | 0.0932 | 0.9989 |
| Mean | Depth Anything 3 | 0.0861 | 0.1462 | 0.9994 |

VGGT achieved higher 3D-AJ and APD-3D scores on both sequences. The high OA scores mainly reflect the use of ground-truth visibility rather than independent occlusion prediction.

## 4. Temporal Scale Consistency

Temporal scale consistency was evaluated using the relative standard deviation of the per-frame median ground-truth-to-predicted depth ratios.

| Sequence | VGGT | Depth Anything 3 |
|---|---:|---:|
| Apartment | 10.20% | 12.04% |
| Juggle | 5.43% | 10.75% |

VGGT demonstrated lower temporal scale variation on both sequences. Since the evaluation applies a single global median scale per sequence, temporal scale variations cannot be fully corrected by global alignment.

## 5. Caching

Both estimators successfully processed all 450 frames of the two selected sequences. Depth maps, intrinsics, and camera poses were cached for subsequent experiments.

All four cached outputs contained finite, positive depth values, and the first camera pose was the identity matrix.

## 6. Conclusion – Answer to Q7

VGGT can be adapted to 3D tracking by combining 2D trajectories with its own estimated depth maps and camera parameters. Depth Anything 3 provides an alternative source of depth and camera parameters using the same lifting interface.

In the depth-only upper-bound experiments, VGGT produced more accurate 3D reconstructions and lower temporal scale variation than Depth Anything 3.

These results support using VGGT depth for subsequent 3D tracking experiments on the selected subset. However, the evaluation covers only two sequences and uses ground-truth intrinsics and visibility. End-to-end tracking performance and estimated camera pose accuracy require further evaluation.