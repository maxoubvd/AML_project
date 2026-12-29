# Step 1 – D4RT on TAPVid-3D (Q1 and Q2)

This file covers D4RT. The VGGT part of Q1 and Q2 is in [`docs/vggt_step1_findings.md`](../docs/vggt_step1_findings.md).

## Q1: What the evidence supports

**Paper fact:** D4RT decodes each query independently; the query decoder has no query-to-query self-attention. **Hypothesis:** this design may permit temporally jittery predictions. The paper does not claim that independent decoding causes jitter.

### Pipeline and protocol audit

- **Reference frame:** The official metric treats GT Z as camera depth in its `Z / sqrt(fx * fy)` threshold, and the TAPVid-3D loader exposes per-frame camera-coordinate tracks. The [D4RT wrapper](../src/tracking/d4rt.py) queries Open-D4RT with `t_cam=t_tgt` and returns `tracks_xyz_local`; it does not score the separate frame-0-reference `tracks_xyz_ref0`. This matches the benchmark convention.
- **Intrinsics:** GT intrinsics are not passed into D4RT inference. They are used for TAPVid-3D's depth-adaptive scoring thresholds, as in the [official evaluator](../src/evaluation/metrics.py). The official evaluator resizes the shortest image side to 256 and scales `(fx, fy, cx, cy)` by the same factor; `evaluate_3d` does likewise. The metric uses `Z / sqrt(fx * fy)` as its threshold multiplier and global median norm scaling.
- **Coordinates and queries:** Official `(x,y,t)` queries are loaded in file order as `(t,x,y)`. The tracker normalizes pixels by `(W-1,H-1)`, clips to `[0,1]`, resizes the video to the configured `256×256`, and supplies the original `W/H` aspect-ratio token. This matches the normalization and native-aspect-ratio handling in the [Open-D4RT WorldTrack evaluator](../Open-d4rt/eval_track3d_in_worldtrack.py). The checkpoint's UV embedding expects `[0,1]` coordinates. Three query locations across two sequences are slightly out of bounds; those were clipped, none dropped:

  | Sequence | Query index | Pixel `(x,y)` | Clipped edge |
  |---|---:|---:|---|
  | DriveTrack `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | 185 | (59.366, 1279.931) | Bottom |
  | PStudio `basketball_22` | 12 | (170.837, -6.146) | Top |
  | PStudio `basketball_22` | 36 | (304.817, -2.933) | Top |
- **Validation:** Existing cached predictions match source metadata exactly. Cached metric regeneration changed none of the prior metrics; the saved comparison records zero delta. The existing fresh short-clip control also reproduced cached tracks and visibility exactly, using one full-clip call and no anchor-clip calls per DriveTrack sequence.

No reference-frame, intrinsics-scaling, query-order, or coordinate-normalization bug was confirmed. The 2.59% DriveTrack mean is from three selected Open-D4RT sequences, whereas the paper's 25.70% is reported for its broader evaluation; these are not like-for-like results. The discrepancy remains unexplained and cannot be attributed to a specific pipeline component from the available evidence.

## Evaluation scope and official metrics

The evaluation uses the released Open-D4RT 32-frame checkpoint, official queries, and the shared TAPVid-3D evaluator with median scaling. All 256 official queries were retained for each DriveTrack clip; all 87 were retained for PStudio. DriveTrack clips are 1920 × 1280 and contain 24, 24, and 25 frames; PStudio `basketball_22` is 640 × 360 and contains 150 frames. No ADT result is included. GT self-evaluation returned 100% for 3D-AJ, APD_3D, and OA on all four sequences.

| Sequence | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| DriveTrack `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | 5.73% | 10.56% | 89.06% |
| DriveTrack `...4967385055468388261...YuocLEg` | 0.00% | 0.00% | 93.28% |
| DriveTrack `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | 2.03% | 3.73% | 86.23% |
| **DriveTrack mean (3 clips)** | **2.59%** | **4.76%** | **89.52%** |
| PStudio `basketball_22` | 9.29% | 15.00% | 81.57% |
| **Four-sequence mean** | **4.27%** | **7.32%** | **87.54%** |

| Dataset | Result | Coverage | GT intrinsics at inference | 3D-AJ | APD_3D | OA |
|---|---|---|---|---:|---:|---:|
| DriveTrack | Published D4RT, Table 4 | Paper evaluation | No | 25.70% | 34.50% | 87.50% |
| DriveTrack | Open-D4RT here | Three selected clips | No | 2.59% | 4.76% | 89.52% |
| PStudio | Published D4RT, Table 4 | Paper evaluation | No | 13.80% | 18.60% | — |
| PStudio | Open-D4RT here | `basketball_22` | No | 9.29% | 15.00% | 81.57% |

Our canonical metrics are in [`3d/d4rt_step1_official.csv`](./3d/d4rt_step1_official.csv). They describe a small subset and a different implementation, not a replication of the paper's evaluation.

### Temporal jitter

For each point with valid consecutive observations, jitter is the magnitude of the second temporal difference of its 3D position. Predictions and GT are transformed from per-frame camera coordinates to world coordinates using the sequence extrinsics, after one global norm-based scale alignment per sequence. This is a separate diagnostic, not an official TAPVid-3D metric. GT points are called static when their maximum distance from their median world position is at most 0.05 m; otherwise they are moving.

| DriveTrack sequence | Category | Points | Predicted jitter | GT jitter | Excess |
|---|---|---:|---:|---:|---:|
| `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | Moving | 253 | 0.175167 | 0.010743 | 0.164425 |
| `...4967385055468388261...YuocLEg` | Moving | 250 | 0.153298 | 0.003007 | 0.150291 |
| `...4967385055468388261...YuocLEg` | Static | 2 | 0.062273 | 0.002107 | 0.060165 |
| `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | Moving | 241 | 0.166922 | 0.002303 | 0.164619 |

The existing fresh, unstitched short-clip control exactly matched cached predictions and the jitter rows above for all three clips. This supports an observation of excess jitter on these selected clips without temporal stitching; it does not show that independent query decoding caused it. Only two points were classified as static, so no static-versus-moving conclusion is supported.

PStudio has no per-frame extrinsics. TAPVid-3D documentation and sample generation identify `basketball_22` as a fixed camera (camera 22); no numerical pose-stability test is available. In camera coordinates its predicted jitter is 0.046636, GT jitter 0.006761, and excess 0.039876 across 87 points (6.90× GT). This is consistent with the DriveTrack observation, but is not independent confirmation of camera stability.

**Q1 conclusion:** The results support excess predicted temporal jitter relative to GT in the evaluated DriveTrack moving-point tracks, and in the PStudio camera-coordinate diagnostic. They do not establish its cause, a general D4RT limitation, or the causal effect of independent query decoding.

## Q2: Qualitative examples

The world-coordinate figures show selected high-excess-jitter points and are illustrative, not representative:

1. [DriveTrack example 1](./3d/figures_step1/tapvid3d_454855130179746819_4580_000_4600_000_3_Tp7NNR8Q4eUSddOseCBzfw_trajectory.png), point 81; sequence 3D-AJ 5.73%, APD_3D 10.56%, OA 89.06%. Prediction oscillates and remains offset from the smoother GT trace.
2. [DriveTrack example 2](./3d/figures_step1/tapvid3d_4967385055468388261_720_000_740_000_2_E1nhanHGnZC0FABYuocLEg_trajectory.png), point 61; 3D-AJ 0.00%, APD_3D 0.00%, OA 93.28%. The spatial prediction diverges despite higher visibility accuracy.
3. [DriveTrack example 3](./3d/figures_step1/tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA_trajectory.png), point 240; 3D-AJ 2.03%, APD_3D 3.73%, OA 86.23%. Prediction departs from GT over the displayed intervals.

## Limitations

- Four sequences are not representative of the full TAPVid-3D benchmark; the eligibility criterion for the three short DriveTrack clips was retrospective.
- The paper comparison differs in implementation and evaluation coverage. The low scores' cause remains unresolved.
- The jitter comparison is diagnostic, not an official metric or a causal test; the static category has only two points.
- PStudio's fixed-camera convention supports camera-coordinate comparison, but numerical pose stability is unavailable.
- Selected qualitative points illustrate failure cases, not average performance.
