# Why every "2D tracker + VGGT depth" row was at 3D-AJ ≈ 0.02 on juggle_5

Date: 2026-12-21. Evidence: one sequence (Panoptic Studio `juggle_5`, 150 frames, 461 official queries), so treat it as preliminary for the other splits. ADT `Apartment_release_clean_seq148_7` was not available locally and was not rerun.

## Symptom

In `results/3d/table.csv` (before this fix), all five lifted baselines scored about 0.02 3D-AJ on juggle_5, CoTracker3 included, while the `vggt_gt2d` upper bound (GT 2D tracks + the same VGGT depth) scored 0.185. The end-to-end `vggt_3d` row was 0.015. The gap had been attributed to VGGT window drift (`docs/next_steps.md`), but CoTracker3 does not use VGGT for 2D, so drift could not explain its row.

## Diagnosis

`scripts/diagnose_3d_intrinsics.py` lifts the same cached VGGT depth (`VGGTDepth`, window 8, overlap 2) with every combination of 2D positions, visibility and intrinsics, and scores it with `evaluate_3d`:

| Row | 2D positions | Visibility | Intrinsics | 3D-AJ | APD_3D | OA |
|---|---|---|---|---:|---:|---:|
| A (= `vggt_gt2d`) | GT | GT | dataset | 0.185 | 0.286 | 0.999 |
| B | GT | GT | VGGT | **0.020** | 0.037 | 0.999 |
| C (old `cotracker3_depth`) | CoTracker3 | CoTracker3 | VGGT | 0.021 | 0.038 | 0.926 |
| D (new `cotracker3_depth`) | CoTracker3 | CoTracker3 | dataset | **0.160** | 0.247 | 0.926 |
| E | CoTracker3 | GT | dataset | 0.163 | 0.250 | 0.996 |
| F | GT | CoTracker3 | dataset | 0.179 | 0.278 | 0.927 |
| C (old `lk_depth`) | LK | LK | VGGT | 0.020 | 0.038 | 0.912 |
| D (new `lk_depth`) | LK | LK | dataset | **0.127** | 0.209 | 0.912 |

Row B shows that, with perfect 2D tracks, swapping the dataset intrinsics for VGGT's is enough to fall from 0.185 to 0.020. The cause is the intrinsics that `Lifted3D`, `DinoConstantVelocity3DTracker` and `VGGT3DTracker` took from the depth cache:

- dataset: fx, fy = 465.6, 464.5 px; cx, cy = 311.0, 186.7;
- VGGT (median over frames): fx, fy = 668.5, 663.8 px (629–707 across frames); cx, cy = 320, 180 (VGGT assumes the image centre).

A focal 43% too long shrinks X and Y by 0.70 relative to Z. The metric's global median rescaling multiplies all three coordinates by one factor, so it cannot correct this anisotropic error, and at TAPVid-3D's thresholds almost every point fails.

With the dataset intrinsics, the 2D tracker becomes the main factor, as expected: CoTracker3 0.160 against LK 0.127, both below the GT-2D bound of 0.185. Rows E and F show that CoTracker3 loses more through its positions (0.163) than through its visibility (0.179).

Paper statement vs our inference: the TAPVid-3D paper (Sec. 4) states that its "2D tracker + depth" baselines "unproject using the camera intrinsics" of the dataset, which every sample provides. That VGGT's focal error is what breaks our rows is our inference from rows A–D above.

## Fix (branch `fix/3d-dataset-intrinsics`)

- `Lifted3D`, `DinoConstantVelocity3DTracker` and `VGGT3DTracker` take `intrinsics_source="dataset"` (default) or `"estimated"` (the previous behaviour, kept as an ablation). With `"dataset"`, the sample's (fx, fy, cx, cy) replaces the estimator's for lifting and projection; depth and poses still come from VGGT.
- The `VGGT3DTracker` checkpoint hash still covers the cached VGGT geometry only, so saved query-group checkpoints remain valid.
- `tests/test_lifted.py`: samples now carry intrinsics, and two new tests check that dataset intrinsics are used by default and are required.
- Check with `scripts/evaluate.py` on juggle_5 (`--subset configs/subsets/vggt_juggle_5.txt`, CSVs `results/3d/<tracker>_vggt_juggle_5.csv`), same VGGT depth cache:

| Tracker | 3D-AJ before (VGGT intrinsics) | 3D-AJ after (dataset intrinsics) | APD_3D after | OA after |
|---|---:|---:|---:|---:|
| `cotracker3_depth` | 0.021 | **0.160** | 0.247 | 0.926 |
| `lk_dino_depth` | 0.019 | **0.130** | 0.213 | 0.922 |
| `lk_depth` | 0.020 | **0.127** | 0.209 | 0.912 |
| `dino_cv_3d` | 0.018 | **0.105** | 0.171 | 0.916 |
| `dino_sim_depth` | 0.018 | **0.104** | 0.172 | 0.921 |
| `vggt_gt2d` (upper bound, unchanged) | 0.185 | 0.185 | 0.286 | 0.999 |

The ranking now follows the 2D ranking on DAVIS (CoTracker3 first, then LK + DINOv3), and every row stays below the GT-2D bound.

## To do

- Rerun the five lifted baselines and `vggt_3d` on both test sequences, and regenerate `results/3d/table.csv`. `vggt_3d` can reuse its saved query-group checkpoints, so no VGGT tracking inference is needed, only the lifting.
- An earlier local test (2026-12-14, not pushed) reported that GT intrinsics made VGGT lifting *worse* on juggle. Rows A and B say the opposite. That test may have used another depth cache (window 16, overlap 4), so it is worth checking which cache it read.
