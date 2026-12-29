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

The end-to-end tracker is implemented in [`src/tracking/vggt_3d.py`](../src/tracking/vggt_3d.py) and registered in [`scripts/evaluate.py`](../scripts/evaluate.py) as `vggt_3d`. It groups official queries by query time and tracks each group forward and backward through eight-frame windows with a two-frame overlap. The first window starts from the annotated point, each later one from the position predicted by the previous window. The 2D tracks are then lifted with cached VGGT depth and, since 2026-12-22, the **dataset intrinsics**. `lift_tracks` already returns coordinates in each frame's camera coordinate system, which is the shared `evaluate_3d` convention.

Final results on the canonical sequences (`results/3d/adt_apartment/vggt_3d.csv`, `results/3d/vggt_3d_juggle_5.csv` and, for the ablation, `results/3d/vggt_3d_vggt_k_tapvid3d_test.csv`):

| Sequence | Evaluation | 3D-AJ | APD_3D | OA |
|---|---|---:|---:|---:|
| Apartment | VGGT end-to-end | 0.056 | 0.154 | 0.637 |
| Apartment | VGGT end-to-end, VGGT intrinsics (ablation) | 0.040 | 0.109 | 0.637 |
| Apartment | GT-2D upper bound | 0.154 | 0.252 | 1.000 |
| Juggle | VGGT end-to-end | 0.050 | 0.093 | 0.895 |
| Juggle | VGGT end-to-end, VGGT intrinsics (ablation) | 0.015 | 0.029 | 0.895 |
| Juggle | GT-2D upper bound | 0.185 | 0.286 | 0.999 |

These rows replace the first Juggle run (3D-AJ 0.015), which was lifted with VGGT's intrinsics. The Apartment run took 13 h 15 min on an RTX 4060 laptop GPU (281 query groups). The gap to the upper bound is analysed in [step3_analysis.md](step3_analysis.md): on Juggle it comes almost entirely from the 2D positions, on Apartment from both positions and visibility.

### Recovered Juggle 2D-AJ

This diagnostic uses the tracks of the first Juggle run. They come from the same chained-window tracker, and the intrinsics do not affect them. Ground-truth 2D tracks were projected from the 3D annotations with the sample intrinsics and scored with the official TAP-Vid metric, in `strided` mode because 458 queries have visible ground truth before their query frame. The 2D-AJ is **0.200**, with APD 0.313 and OA 0.894. See [`vggt_2d_juggle_5.csv`](./2d/vggt_2d_juggle_5.csv) and the [checkpoint evaluation details](./2d/vggt_2d_juggle_5_checkpoint_eval.md).

## 8. Conclusion – Answer to Q7

VGGT can be adapted to 3D tracking by lifting its 2D tracks with its own estimated depth. It works end to end but reaches only 0.053 3D-AJ on average, against 0.169 with perfect 2D tracks. Two choices matter:

- **Intrinsics:** the dataset intrinsics double the score of VGGT's own (0.053 against 0.027).
- **Depth:** with perfect 2D tracks, VGGT depth is better than Depth Anything 3 (0.169 against 0.086). VGGT also had the lower temporal scale variation in the prior diagnostic of section 5.

All of this rests on two sequences. The comparison with the baselines and D4RT is in [step3_analysis.md](step3_analysis.md).
