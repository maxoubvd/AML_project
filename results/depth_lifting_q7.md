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

## 3. Official Query Validation and Cache Reuse

The Q7 evaluation uses the canonical official Apartment sample and canonical PStudio Juggle sample:

| Sequence | Frames | Image size | Official queries |
|---|---:|---:|---:|
| Apartment | 300 | 512 × 512 | 830 |
| Juggle | 150 | 640 × 360 | 461 |

For Apartment, the generated sample's query coordinates, timestamps, order, tracks, and visibility match the official annotation across all 830 queries. The official TAPVid-3D loader converts `queries_xyt` from `(x, y, t)` to `(t, x, y)` without changing row order. The official annotation's `extrinsics_w2c` is retained in the separate [annotation NPZ](../cache/official_tapvid3d/adt/Apartment_release_clean_seq148_7.npz); the generated sample does not include that field, and it is not needed by this GT-2D upper-bound evaluator.

The canonical [Juggle sample](../../AML_project/data/tapvid3d/pstudio/pstudio/juggle_5.npz) contains 461 queries; the 462-query WorldTrack variant was not used. Its 150 decoded frames match the WorldTrack frames pixel-for-pixel. Likewise, all 300 decoded frames in the [generated Apartment sample](../cache/official_tapvid3d/generated_adt_single/Apartment_release_clean_seq148_7.npz) match the [WorldTrack Apartment sample](../../AML_project/Open-d4rt/data/worldtrack_release/adt_mini/Apartment_release_clean_seq148_7.npz) pixel-for-pixel.

Both estimators' existing depth, intrinsics, and camera-pose caches align with these frame sequences: Apartment has 300 entries and Juggle has 150. Since the decoded canonical frames are identical to the frames used by the WorldTrack-based cache pipeline, these caches were reused without repeating depth estimation.

## 4. Canonical GT-2D Depth Upper-Bound Evaluation

The registered `vggt_gt2d` and `depth_anything_gt2d` trackers combine ground-truth 2D projections, visibility, and intrinsics with each estimator's cached depth. The shared `scripts/evaluate.py` evaluator uses the official TAPVid-3D 3D metrics with median scaling. These results isolate depth-lifting error; they are not end-to-end tracking results.

| Sequence | Depth estimator | 3D-AJ | APD_3D | OA |
|---|---|---:|---:|---:|
| Apartment | VGGT | 0.1539871089543935 | 0.2516267020923281 | 0.9999036144578314 |
| Juggle | VGGT | 0.1848586664634879 | 0.2855747947441955 | 0.9989154013015183 |
| Mean | VGGT | 0.1694228877089407 | 0.2686007484182618 | 0.9994095078796749 |
| Apartment | Depth Anything 3 | 0.1215748307562456 | 0.1991179010295583 | 0.9999036144578314 |
| Juggle | Depth Anything 3 | 0.0507243284210585 | 0.0932638420118993 | 0.9989154013015183 |
| Mean | Depth Anything 3 | 0.08614957958865205 | 0.1461908715207288 | 0.9994095078796749 |

The canonical two-sequence CSVs are [`vggt_gt2d_q7_canonical.csv`](./3d/vggt_gt2d_q7_canonical.csv) and [`depth_anything_gt2d_q7_canonical.csv`](./3d/depth_anything_gt2d_q7_canonical.csv). The Juggle rows reuse the completed canonical 461-query evaluations; Apartment was evaluated with its official 830 queries. VGGT achieved higher 3D-AJ and APD_3D scores on both sequences. The high OA scores mainly reflect reuse of ground-truth visibility rather than independent occlusion prediction.

## 5. Temporal Scale Consistency

Temporal scale consistency was evaluated using the relative standard deviation of the per-frame median ground-truth-to-predicted depth ratios.

The following existing diagnostic is retained; it was computed on the earlier `tapvid3d_test` inputs, including the 462-query WorldTrack Juggle sample, and was not recomputed as part of the canonical CSV update. It should therefore be read as a prior depth-scale diagnostic, not as a metric from the canonical two-sequence evaluation.

| Sequence | VGGT | Depth Anything 3 |
|---|---:|---:|
| Apartment | 10.20% | 12.04% |
| Juggle | 5.43% | 10.75% |

VGGT demonstrated lower temporal scale variation on both sequences. Since the evaluation applies a single global median scale per sequence, temporal scale variations cannot be fully corrected by global alignment.

## 6. Caching

Both estimators successfully processed all 450 frames of the two selected sequences. Depth maps, intrinsics, and camera poses were cached for subsequent experiments.

All four cached outputs contain finite, positive depth values, and the first camera pose is the identity matrix. Their frame counts and resolutions match the canonical samples, and the frame-level pixel comparisons above verify reuse against the canonical RGB inputs.

## 7. End-to-End VGGT 3D Tracking

The end-to-end tracker is implemented in [`src/tracking/vggt_3d.py`](../src/tracking/vggt_3d.py) and registered in [`scripts/evaluate.py`](../scripts/evaluate.py) as `vggt_3d`. It groups official queries by query time, anchors each path at its query frame, and tracks forward and backward through eight-frame windows with two-frame overlap. It then lifts the predicted 2D tracks using cached VGGT depth and intrinsics, transforms through the cached camera-to-world poses, and returns per-frame camera-coordinate tracks for the shared `evaluate_3d` metrics.

A minimal end-to-end smoke test passed on canonical Juggle using three frames and six queries across two query times. It exercised query-anchored tracking, cached lifting and pose conversion, and `evaluate_3d`; it took about 28.68 seconds including model loading, with about 4.69 GiB peak allocated on the RTX 3050 6 GB GPU.

A separate current-configuration window benchmark measured approximately 6.80 seconds per typical Apartment window and 3.41 seconds per typical Juggle window. Peak allocated/reserved GPU memory was 5,070/5,784 MiB for Apartment and 4,492/4,904 MiB for Juggle. Based on 14,147 Apartment and 3,725 Juggle query-anchored window calls, the full two-sequence run is estimated at approximately 30.2 hours on this GPU.

### Completed Juggle run

The canonical Juggle evaluation used 461 queries over 150 frames. It completed all 147 query-time groups on a Google Colab Tesla T4 in 2 hours, 40 minutes, and 7 seconds, including model download and initialization. All 147 checkpoint files and the final CSV were saved to Google Drive. The metrics below are from [`vggt_3d_vggt_juggle_5.csv`](./3d/vggt_3d_vggt_juggle_5.csv).

| Sequence | Evaluation | 3D-AJ | APD_3D | OA |
|---|---|---:|---:|---:|
| Juggle | VGGT end-to-end | 0.014809348421894125 | 0.028884946861116777 | 0.8950253073029646 |
| Juggle | VGGT GT-2D upper bound | 0.1848586664634879 | 0.2855747947441955 | 0.9989154013015183 |

The end-to-end metrics are lower than the canonical VGGT GT-2D upper-bound metrics on Juggle. This comparison reports the measured difference and does not attribute it to a particular cause. The upper-bound result uses ground-truth 2D tracks, intrinsics, and visibility, whereas the end-to-end result evaluates the full tracker and lifting pipeline.

The Apartment end-to-end evaluation was interrupted after 6 of 281 query-time groups. Checkpoint persistence for Apartment has not yet been verified, so no Apartment end-to-end metrics or combined end-to-end mean are reported. The earlier 30.2-hour estimate was a benchmark-based estimate for running both sequences on the benchmark GPU; it is not a measured runtime for this Colab run.

## 8. Conclusion – Answer to Q7

VGGT can be adapted to 3D tracking by combining 2D trajectories with its own estimated depth maps and camera parameters. Depth Anything 3 provides an alternative source of depth and camera parameters using the same lifting interface.

In the canonical depth-only upper-bound metrics, VGGT produced higher 3D-AJ and APD_3D scores than Depth Anything 3. VGGT also had lower temporal scale variation in the retained prior diagnostic; that diagnostic was not recomputed on the canonical queries.

The canonical depth upper-bound evaluation covers two sequences and uses ground-truth 2D tracks, intrinsics, and visibility. The completed canonical Juggle end-to-end run has lower 3D-AJ, APD_3D, and OA than its VGGT GT-2D comparison. Apartment is incomplete, so the end-to-end comparison is limited to Juggle and no combined end-to-end mean is reported. Apartment checkpoint persistence remains unverified.