# Step 1 – D4RT on TAPVid-3D (Q1 and Q2)

## Q1: Architectural fact and experimental hypothesis

**Architectural fact from the D4RT paper:** D4RT decodes each query independently from a shared video representation; the query decoder does not apply self-attention between queries. This is a design property, not evidence that predictions must be temporally inconsistent.

**Our hypothesis:** without explicit coupling between predictions at adjacent times, D4RT may produce excess temporal jitter or drift in a 3D point trajectory. This is our inference, not a limitation claimed by the authors. The experiments below test whether Open-D4RT's predicted trajectories are less temporally smooth than the ground truth; they cannot establish that query independence caused any observed difference.

## Experimental setup and protocol

- Model: Open-D4RT, using the released 32-frame checkpoint.
- Benchmark: four selected TAPVid-3D sequences: three DriveTrack clips and PStudio `basketball_22`.
- Queries: original benchmark queries. All 256 official queries were retained for each DriveTrack sequence; all 87 were retained for PStudio.
- Official metrics: 3D-AJ, APD_3D, and OA, evaluated with the shared TAPVid-3D evaluator and its global median scaling protocol.
- Temporal diagnostic: second-difference magnitude of 3D position after a single global norm-based scale alignment per sequence. For DriveTrack, trajectories are transformed to world coordinates using each sequence's camera extrinsics. PStudio is analyzed in camera coordinates (see below). This is a separate jitter analysis, not an official TAPVid-3D metric.
- No ADT run is included or claimed.

**Retrospective eligibility criterion (not the original selection rule):** for the short-clip DriveTrack analysis, a sequence is eligible if it has 3–32 frames and valid matching official annotations and predictions. All three locally available DriveTrack sequences meet the frame-count criterion (24, 24, and 25 frames). `basketball_22` is a supplementary fixed-camera example, not a DriveTrack short-clip selection. The criterion was stated retrospectively; it does not imply that the original sequence selection followed this rule or make the subset representative.

### Input and query validation

The three DriveTrack clips are 1920 × 1280 (native aspect ratio 1.5); `basketball_22` is 640 × 360 (16:9). The tracker normalizes pixel query coordinates as `x/(W-1), y/(H-1)`, clips normalized coordinates to `[0, 1]`, and passes the original `W/H` as the native aspect ratio. Source dimensions and cached metadata were checked against the official samples.

Exactly three official query locations lie outside their image bounds and are therefore clipped at inference; none was dropped:

| Sequence | Zero-based query index | Source pixel `(x, y)` | Clipped edge |
|---|---:|---:|---|
| DriveTrack `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | 185 | (59.366, 1279.931) | bottom |
| PStudio `basketball_22` | 12 | (170.837, -6.146) | top |
| PStudio `basketball_22` | 36 | (304.817, -2.933) | top |

### GT sanity check

The shared evaluator was run on GT tracks for all four sequences. Each returned 1.0 (100%) for every metric, as expected for this self-consistency check.

| Sequence | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| DriveTrack `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | 100% | 100% | 100% |
| DriveTrack `...4967385055468388261...YuocLEg` | 100% | 100% | 100% |
| DriveTrack `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | 100% | 100% | 100% |
| PStudio `basketball_22` | 100% | 100% | 100% |

### Regenerated official metrics

Metrics were regenerated from cached predictions using the updated shared evaluator with official queries and median scaling; inference was not run. Cached source metadata matched exactly for all four sequences. The regenerated values match the previous CSV exactly (zero delta for all metrics). The canonical deliverable is [`results/3d/d4rt_step1_official.csv`](./3d/d4rt_step1_official.csv); values below are the unweighted four-sequence mean.

| Dataset / sequence | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| DriveTrack `tapvid3d_454855130179746819_4580_000_4600_000_3_Tp7NNR8Q4eUSddOseCBzfw` | 5.73% | 10.56% | 89.06% |
| DriveTrack `tapvid3d_4967385055468388261_720_000_740_000_2_E1nhanHGnZC0FABYuocLEg` | 0.00% | 0.00% | 93.28% |
| DriveTrack `tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA` | 2.03% | 3.73% | 86.23% |
| PStudio `basketball_22` | 9.29% | 15.00% | 81.57% |
| **Four-sequence mean** | **4.27%** | **7.32%** | **87.54%** |

## Comparison with D4RT paper Table 4

Reference: Table 4 of “Efficiently Reconstructing Dynamic Scenes One D4RT at a Time.” The published results below are for D4RT without ground-truth intrinsics; our results are from Open-D4RT.

| Dataset | Result | Evaluation coverage | GT intrinsics | 3D-AJ | APD_3D | OA |
|---|---|---|---|---:|---:|---:|
| DriveTrack | Published D4RT (Table 4) | Paper evaluation | No | 25.70% | 34.50% | 87.50% |
| DriveTrack | Our Open-D4RT | Three sequences | — | 2.59% | 4.76% | 89.52% |
| PStudio | Published D4RT (Table 4) | Paper evaluation | No | 13.80% | 18.60% | — |
| PStudio | Our Open-D4RT | `basketball_22` | — | 9.29% | 15.00% | 81.57% |

These are separate dataset comparisons, but they are not strictly like-for-like: our results use a different implementation and cover three DriveTrack sequences and one PStudio sequence, while Table 4 reports the paper's evaluation coverage. The differences should not be attributed to the D4RT architecture or generalized beyond these evaluated results.

## Temporal jitter versus ground truth

For each valid point, jitter is the magnitude of the second temporal difference of its 3D position. The DriveTrack diagnostic uses world-coordinate trajectories, obtained with each sequence's camera extrinsics, and a single global norm-based scale alignment per sequence. The table reports mean point-level jitter for each category. `Excess` is predicted minus ground-truth jitter; larger positive values mean the prediction is less smooth than the GT under this diagnostic.

Points are classified from GT world-coordinate motion: a point is static when its maximum distance from its median trajectory position is at most 0.05 m; otherwise it is moving.

| DriveTrack sequence | Category | Points | Predicted jitter | GT jitter | Excess |
|---|---|---:|---:|---:|---:|
| `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | Moving | 253 | 0.175167 | 0.010743 | 0.164425 |
| `...4967385055468388261...YuocLEg` | Moving | 250 | 0.153298 | 0.003007 | 0.150291 |
| `...4967385055468388261...YuocLEg` | Static | 2 | 0.062273 | 0.002107 | 0.060165 |
| `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | Moving | 241 | 0.166922 | 0.002303 | 0.164619 |

Across the three DriveTrack sequences, moving points have higher predicted than GT jitter. The static category contains only two points in one sequence, too few to support a reliable static-versus-moving comparison.

### Fresh short-clip control

Fresh inference was completed on all three DriveTrack clips (24, 24, and 25 frames) with the 32-frame checkpoint and all 256 official queries. Instrumentation confirmed one `_run_full_clip_queries` call and zero temporal anchor-clip calls per sequence: these were actual single-clip runs, without temporal stitching. Fresh tracks, visibility, annotations, and point-level jitter tables exactly matched the cached results. The fresh runs therefore confirm the same positive moving-point excess jitter in all three clips under the unstitched path; they rule out temporal stitching as a necessary condition for the observed excess in these runs.

| DriveTrack sequence | Fresh predicted jitter | GT jitter | Excess |
|---|---:|---:|---:|
| `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | 0.175167 | 0.010743 | 0.164425 |
| `...4967385055468388261...YuocLEg` | 0.153298 | 0.003007 | 0.150291 |
| `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | 0.166922 | 0.002303 | 0.164619 |

### PStudio camera-coordinate result

PStudio source data intentionally has no per-frame extrinsics. The TAPVid-3D format documentation states that Panoptic Studio cameras are static, and the sample-generation path identifies `basketball_22` as camera 22 across the sequence. This supports comparing the archived coordinates in that camera frame without inventing identity extrinsics. The evidence is a dataset convention, not an independent numerical test of camera pose stability; the archive has no per-frame pose or stability flag.

Using the original global median norm scale alignment and second-difference calculation in camera coordinates, `basketball_22` has predicted jitter 0.046636, GT jitter 0.006761, and excess 0.039876 across 87 points (jitter ratio 6.90). This is consistent with the DriveTrack finding, but is a camera-coordinate diagnostic and not part of the official metric.

## Q2: Qualitative examples

The figures are world-coordinate trajectories; the listed 3D-AJ, APD_3D, and OA are sequence-level official metrics. Points were selected for high excess jitter and are illustrative cases, not representative samples.

1. [DriveTrack example 1](./3d/figures_step1/tapvid3d_454855130179746819_4580_000_4600_000_3_Tp7NNR8Q4eUSddOseCBzfw_trajectory.png), point 81. Sequence metrics are 3D-AJ 5.73%, APD_3D 10.56%, and OA 89.06%. The GT trajectory changes smoothly over the plotted interval, while the prediction oscillates and remains offset, especially in X and Y. This illustrates a trajectory-level discrepancy; it does not identify its cause.
2. [DriveTrack example 2](./3d/figures_step1/tapvid3d_4967385055468388261_720_000_740_000_2_E1nhanHGnZC0FABYuocLEg_trajectory.png), point 61. Sequence metrics are 3D-AJ 0.00%, APD_3D 0.00%, and OA 93.28%. The plotted prediction diverges from GT, including a marked change in X and drift in the other coordinates. The zero spatial scores alongside higher OA show that visibility accuracy alone does not imply accurate 3D positions.
3. [DriveTrack example 3](./3d/figures_step1/tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA_trajectory.png), point 240. Sequence metrics are 3D-AJ 2.03%, APD_3D 3.73%, and OA 86.23%. The prediction departs from GT across the displayed intervals, with visible gaps in both traces; it illustrates poor spatial agreement in this selected case.

## Limitations and conclusion

- Official metrics cover only four selected sequences, not the full TAPVid-3D benchmark. ADT was not run and no ADT result is claimed.
- The eligibility rule is retrospective, and the subset is small and not representative.
- Only two points are classified as static, so the static-versus-moving difference is inconclusive.
- The cause of the low spatial scores—especially the zero 3D-AJ and APD_3D on one DriveTrack sequence—remains unresolved. Higher OA does not explain the spatial failure.
- The qualitative points were selected for high excess jitter and should not be read as average model performance.
- The results are from Open-D4RT. The comparison with paper Table 4 is not like-for-like and does not establish a general limitation of D4RT.
- The fresh short-clip runs show excess jitter without temporal stitching, but do not establish independent query decoding as its cause. Other model, representation, calibration, or inference factors have not been isolated.
- PStudio's fixed-camera convention supports temporal camera-coordinate comparison, but numerical pose stability could not be verified from this archive.
