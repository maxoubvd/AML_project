# Step 1 – D4RT on TAPVid-3D (Q1 and Q2)

## Q1: Architectural fact and experimental hypothesis

**Architectural fact from the D4RT paper:** D4RT decodes each query independently from a shared video representation; the query decoder does not apply self-attention between queries. This is a design property, not evidence that predictions must be temporally inconsistent.

**Our hypothesis:** without explicit coupling between predictions at adjacent times, D4RT may produce excess temporal jitter or drift in a 3D point trajectory. This is our inference, not a limitation claimed by the authors. The experiment below tests whether Open-D4RT's predicted trajectories are less temporally smooth than the ground truth; it cannot establish that query independence caused any observed difference.

## Experimental setup and protocol

- Model: Open-D4RT, using the released 32-frame checkpoint.
- Benchmark: four selected TAPVid-3D sequences: three DriveTrack clips and PStudio `basketball_22`.
- Queries: original benchmark queries.
- Official metrics: 3D-AJ, APD_3D, and OA, evaluated with the TAPVid-3D metric and its global median scaling protocol.
- Temporal diagnostic: second-difference magnitude in world coordinates, after one global norm-based scale alignment per sequence. This is a separate jitter analysis, not an official TAPVid-3D metric.
- No ADT run is included or claimed.

The table below transcribes `results/3d/d4rt_step1_official.csv`; the mean is the unweighted mean of the four sequence scores.

## Official TAPVid-3D metrics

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

For each valid point, jitter is the magnitude of the second temporal difference of its 3D position. The diagnostic uses world-coordinate trajectories, obtained with each sequence's camera extrinsics, and a single global norm-based scale alignment per sequence. The table reports the mean point-level jitter for each category. `Excess` is predicted minus ground-truth jitter; larger positive values mean the prediction is less smooth than the GT under this diagnostic.

Points are classified from GT world-coordinate motion: a point is static when its maximum distance from its median trajectory position is at most 0.05 m; otherwise it is moving.

| DriveTrack sequence | Category | Points | Predicted jitter | GT jitter | Excess |
|---|---|---:|---:|---:|---:|
| `...454855130179746819...Tp7NNR8Q4eUSddOseCBzfw` | Moving | 253 | 0.175167 | 0.010743 | 0.164425 |
| `...4967385055468388261...YuocLEg` | Moving | 250 | 0.153298 | 0.003007 | 0.150291 |
| `...4967385055468388261...YuocLEg` | Static | 2 | 0.062273 | 0.002107 | 0.060165 |
| `...9142545919543484617...5AKc-TYQochsSWXpv376cA` | Moving | 241 | 0.166922 | 0.002303 | 0.164619 |

Across the three DriveTrack sequences, moving points have higher predicted than GT jitter. This is evidence of excess jitter in these Open-D4RT results on this subset. The static category contains only two points in one sequence, which is too few to support a reliable static-versus-moving comparison.

PStudio `basketball_22` is included in the official metric table but excluded from this world-coordinate jitter analysis: its source file has no `extrinsics_w2c`, so the available data cannot transform its per-frame camera-coordinate tracks into a shared world coordinate system.

## Q2: Qualitative examples

The figures are world-coordinate trajectories; the listed 3D-AJ, APD_3D, and OA are sequence-level official metrics. Points were selected for high excess jitter and are illustrative cases, not representative samples.

1. [DriveTrack example 1](./3d/figures_step1/tapvid3d_454855130179746819_4580_000_4600_000_3_Tp7NNR8Q4eUSddOseCBzfw_trajectory.png), point 81. Sequence metrics are 3D-AJ 5.73%, APD_3D 10.56%, and OA 89.06%. The GT trajectory changes smoothly over the plotted interval, while the prediction oscillates and remains offset, especially in X and Y. This illustrates a trajectory-level discrepancy; it does not identify its cause.
2. [DriveTrack example 2](./3d/figures_step1/tapvid3d_4967385055468388261_720_000_740_000_2_E1nhanHGnZC0FABYuocLEg_trajectory.png), point 61. Sequence metrics are 3D-AJ 0.00%, APD_3D 0.00%, and OA 93.28%. The plotted prediction diverges from GT, including a marked change in X and drift in the other coordinates. The zero spatial scores alongside higher OA show that visibility accuracy alone does not imply accurate 3D positions.
3. [DriveTrack example 3](./3d/figures_step1/tapvid3d_9142545919543484617_86_000_106_000_2_5AKc-TYQochsSWXpv376cA_trajectory.png), point 240. Sequence metrics are 3D-AJ 2.03%, APD_3D 3.73%, and OA 86.23%. The prediction departs from GT across the displayed intervals, with visible gaps in both traces; it illustrates poor spatial agreement in this selected case.

## Limitations and conclusion

- The official-metric result covers only four selected sequences, not the full TAPVid-3D benchmark. ADT was not run and no ADT result is claimed.
- The jitter comparison covers only three DriveTrack clips because PStudio lacks the extrinsics needed for the world-coordinate analysis.
- Only two points are classified as static, so the static-versus-moving difference is inconclusive.
- The qualitative points were selected for high excess jitter and should not be read as average model performance.
- The results are from Open-D4RT. The comparison with paper Table 4 is not like-for-like and does not establish a general limitation of D4RT.
- The observed jitter is consistent with the hypothesis of temporal inconsistency, but this experiment does not show that independent query decoding caused it.