# Step 3 – 3D point tracking (Q7 to Q10)

The scores of the Q10 table come from `scripts/evaluate.py`, which wraps the official TAPVid-3D metric code. The diagnostics that explain them come from `scripts/analyze_q10.py` and are labelled as such.

**In short.** CoTracker3 + VGGT depth has the best average score. VGGT 3D is held back mostly by its 2D tracking. D4RT depends on the camera: with its own implicit camera it is below the baselines, and with the dataset intrinsics, which the baselines also receive, it matches CoTracker3 + depth on one sequence and stays far behind on the other. All of this rests on two sequences, so it is preliminary.

## Q7: How we adapted VGGT to 3D tracking

VGGT predicts 2D tracks, depth maps and cameras, but no 3D tracks of moving points. Our tracker ([`vggt_3d.py`](../src/tracking/vggt_3d.py)) combines the first two, without any training:

1. **2D tracks.** Points are grouped by query frame and tracked forward and backward with VGGT's tracking head, in windows of 8 frames that overlap by 2. The first window starts from the annotated point, each later one from the position predicted by the previous window. A point is visible when both the visibility and the confidence scores are at least 0.5.
2. **Depth.** VGGT also runs on windows of 8 frames with an overlap of 2. Each window has its own scale, so it is rescaled on the overlap (median depth ratio) and its poses are chained to the previous ones.
3. **Lifting.** The depth `Z` is read at the tracked pixel `(u, v)` with bilinear interpolation, then `X = (u - cx) Z / fx` and `Y = (v - cy) Z / fy`. While a point is hidden, its last visible depth is kept.

**Which intrinsics?** We lift with the intrinsics given by the dataset, as the baselines of the TAPVid-3D paper do. VGGT's own estimate is an ablation. The choice matters: on `juggle_5`, VGGT predicts a focal length of 668 px instead of 466 px. This shrinks X and Y relative to Z, and the metric cannot correct it because it applies a single scale to all three axes ([details](3d/intrinsics_diagnosis.md)).

**Which depth?** With ground-truth 2D tracks, VGGT depth gives a mean 3D-AJ of 0.169, against 0.086 for Depth Anything 3 (small model). VGGT depth is therefore used everywhere ([details](depth_lifting_q7.md)). These 0.169 are also the upper bound of every method that lifts 2D tracks with this depth.

**Not the same 2D tracker as in Q6.** The VGGT row of Q6 uses windows of 20 frames that all start from the annotated query frame, and a tuned visibility rule (`vis × conf > 0.1`). Here the windows are chained and the rule is not tuned. The two VGGT rows must not be read as the same tracker.

## Q8: How we implemented the mandatory baselines

All five baselines share the same VGGT depth, the same dataset intrinsics and the same official queries. Only the tracking changes. The 2D hyper-parameters are those tuned on DAVIS in Step 2; nothing was tuned on TAPVid-3D.

| Baseline | Where the 2D position comes from | Visible when |
|---|---|---|
| LK + depth | pyramidal Lucas-Kanade, chained from frame to frame | forward-backward error below 2 px |
| DINOv3 + depth | most similar DINOv3 patch in the whole frame, each frame on its own | similarity at least 0.85 |
| DINOv3 + depth + constant velocity | most similar patch within 6 patches of the **3D** prediction | similarity at least 0.75 |
| LK + DINOv3 + depth | LK step, checked with DINOv3; if rejected, DINOv3 search around the last position | similarity at least 0.85 |
| CoTracker3 + depth | CoTracker3 (offline model) on the whole video | score above 0.9 (its default) |

**Four of them are a 2D tracker plus lifting** ([`lifted.py`](../src/tracking/lifted.py)). TAPVid-3D queries can be in the middle of the video and every frame is scored, so each tracker runs twice: on the video and on the reversed video. The frames before the query come from the second run. The tracks are then lifted as in Q7.

**Constant velocity works in 3D** ([`dino_cv_3d.py`](../src/tracking/dino_cv_3d.py)):

1. The query point is lifted, then moved to world coordinates with the camera pose of its frame.
2. Its next position is predicted in the world with a constant velocity.
3. The prediction is projected into the next frame. DINOv3 searches only around that pixel.
4. A confident match is lifted back to the world and updates the position and the velocity. Otherwise the prediction is kept and the point is marked hidden.

**Where are camera poses used?** The assignment warns that the baselines assume a common reference frame. In our code the poses are needed in two places: the constant-velocity model, which would otherwise mix up camera motion and point motion, and the Q9 figure. The metric itself compares points in the camera frame of each image, so the other four baselines do not need poses for their score. The poses are VGGT's estimates.

**D4RT** ([`d4rt_lora.py`](../src/tracking/d4rt_lora.py), row `d4rt_stock`) needs no lifting. We ask for the 3D position of each point at each frame, in the camera of that frame. For videos longer than 32 frames, each clip holds the query frame and the frames just before the target.

These 3D points imply a camera of D4RT's own. The second row, `d4rt_dataset_k`, uses the dataset intrinsics instead, like the baselines: D4RT's 2D output gives the pixel, the Z of its 3D output gives the depth, and the lifting formula of Q7 gives X and Y. It reuses the same predictions. The D4RT paper also reports scores with ground-truth intrinsics but does not say how it uses them, so this is our own definition.

## Q9: All methods on the same sample

![Q9 figure](3d/q9_juggle_5.png)

`juggle_5` is a Panoptic Studio video: a man seen from behind moves away from a fixed camera (150 frames, 461 points). The figure shows the same 8 points for every method, chosen at regular intervals in the query list and not by their quality. Predictions are drawn only where the method calls the point visible, after the official median rescaling. The common frame is that of VGGT's estimated poses, because the source file contains none.

The table covers all 461 points. "Missed" is the share of visible points predicted as hidden. A jump is a move of more than 20 cm between two consecutive frames; the ground truth has none.

| Method | Median 3D error | 90th percentile | Jumps | Missed | Hidden points called visible |
|---|---:|---:|---:|---:|---:|
| LK + depth | 9.6 cm | 39 cm | 0.7% | 3% | 75% |
| DINOv3 + depth | 10.2 cm | 36 cm | 2.4% | 0% | 95% |
| DINOv3 + depth + constant velocity | 10.3 cm | 37 cm | 2.2% | 2% | 87% |
| LK + DINOv3 + depth | 9.0 cm | 35 cm | 0.7% | 0% | 96% |
| CoTracker3 + depth | **8.1 cm** | 39 cm | 0.5% | 6% | **26%** |
| VGGT 3D | 19.4 cm | 116 cm | 1.9% | 4% | 89% |
| D4RT | 10.0 cm | 40 cm | **0.0%** | 3% | 38% |

- **CoTracker3** stays closest to the ground truth and has the smallest median error.
- **The two DINOv3 matching methods jump.** Long straight lines cross the figure when the match moves to a similar patch. A small jump in the image can become a large one in depth if it lands on the background.
- **LK + DINOv3** is mostly accurate, but one group of points oscillates in depth, far from the true path.
- **VGGT 3D loses some points completely.** The vertical streaks are points that left the person. One error in ten is above 1.16 m.
- **D4RT is the smoothest**, with almost no jump. Its paths have the right shape but are shifted from the true ones, which fits the camera problem described in Q10. The figure shows its native 3D output.

## Q10: Results on TAPVid-3D

**Protocol.** Two sequences with their official queries, scored in camera coordinates with global median rescaling: ADT `Apartment_release_clean_seq148_7` (300 frames, 830 points, moving camera) and Panoptic Studio `juggle_5` (150 frames, 461 points). 3D-AJ is the average Jaccard, APD the average share of visible points within the 3D thresholds, and OA the occlusion accuracy.

| Method | Intrinsics | 3D-AJ, ADT | 3D-AJ, juggle_5 | **3D-AJ, mean** | APD, mean | OA, mean |
|---|---|---:|---:|---:|---:|---:|
| LK + depth | dataset | 0.027 | 0.127 | 0.077 | 0.143 | 0.769 |
| DINOv3 + depth | dataset | 0.050 | 0.104 | 0.077 | 0.134 | 0.863 |
| DINOv3 + depth + constant velocity | dataset | 0.050 | 0.105 | 0.077 | 0.137 | 0.841 |
| LK + DINOv3 + depth | dataset | 0.062 | 0.130 | 0.096 | 0.162 | 0.866 |
| CoTracker3 + depth | dataset | **0.123** | 0.160 | **0.142** | **0.223** | **0.922** |
| VGGT 3D | dataset | 0.056 | 0.050 | 0.053 | 0.124 | 0.766 |
| D4RT (Open-D4RT), native 3D | not used | 0.028 | 0.097 | 0.063 | 0.102 | 0.918 |
| D4RT (Open-D4RT), dataset intrinsics | dataset | 0.043 | **0.162** | 0.103 | 0.161 | 0.918 |
| *Ablation:* CoTracker3 + depth | VGGT's | 0.080 | 0.021 | 0.051 | 0.085 | 0.922 |
| *Ablation:* VGGT 3D | VGGT's | 0.040 | 0.015 | 0.027 | 0.069 | 0.766 |

Two references help to read these scores. Ground-truth 2D tracks lifted with the same depth reach 0.154 on ADT and 0.185 on `juggle_5`. A point that never moves gets 0.010 and 0.036.

### The intrinsics split the table in two

The D4RT paper (Table 4) reports two separate blocks, with and without ground-truth intrinsics. Our table must be read the same way: only rows with the same intrinsics are on equal terms.

- **With the dataset intrinsics**, CoTracker3 + depth (0.142) is ahead of D4RT (0.103) on average. The two are equal on `juggle_5` (0.160 and 0.162), and the whole difference comes from ADT (0.123 against 0.043). D4RT and LK + DINOv3 + depth (0.096) are too close to be ranked.
- **Without them**, D4RT (0.063) is slightly ahead of CoTracker3 + depth (0.051), with each method ahead on one sequence.
- **VGGT 3D is last on average in both cases**, although it beats D4RT on ADT.

The paper shows the same effect on its full benchmark. For CoTracker3 + VGGT, 3D-AJ is 0.215 with and 0.045 without ground-truth intrinsics on Panoptic Studio, and 0.175 against 0.132 on ADT. Our single sequences follow the same pattern (0.160 against 0.021, and 0.123 against 0.080), which supports our implementation of the lifting.

### What limits each method

Each row replaces one ingredient with the ground truth and keeps the rest (diagnostic, 3D-AJ):

| | ADT | juggle_5 |
|---|---:|---:|
| **VGGT 3D**, as in the table | 0.056 | 0.050 |
| with true visibility | 0.065 | 0.053 |
| with true 2D positions | 0.090 | 0.174 |
| with both (limit set by the depth) | 0.154 | 0.185 |
| **D4RT, native 3D**, as in the table | 0.028 | 0.097 |
| with true visibility | 0.031 | 0.100 |
| with the dataset intrinsics (second row of the table) | 0.043 | 0.162 |
| with true 2D positions and the dataset intrinsics | 0.061 | 0.214 |
| with true depth | 0.161 | 0.240 |

1. **VGGT 3D is limited by its 2D positions.** On `juggle_5` they explain almost the whole gap to the limit. The median 2D error, on a 256×256 grid, is 1.6 px within 10 frames of the query and 16.9 px beyond 50 frames. On ADT it goes from 0.7 px to 102 px beyond 150 frames.
2. **On ADT, VGGT 3D also needs better visibility.** Correcting one of the two is not enough: 0.090 at best, against 0.154 with both. It misses 32% of the visible points, and still 28% within 10 frames of the query, where its positions are very accurate.
3. **D4RT is limited by its 3D geometry.** Its 2D output is good on `juggle_5` (median error 2.6 px), but its 3D points, projected with the dataset intrinsics, land 5.9 px away. The dataset intrinsics fix part of this. On ADT its depth is the largest source of error, and the intrinsics help little. True visibility changes almost nothing.
4. **CoTracker3 + depth is close to the limit of its depth**: 80% of it on ADT and 87% on `juggle_5`. A better 2D tracker would bring little here; better depth would bring more.
5. **The order of the baselines matches Step 2 at the top**: CoTracker3 first, then LK + DINOv3. LK is weaker on ADT, where the camera moves and only 30% of the point positions are visible, than on `juggle_5`. Constant velocity brings nothing over plain DINOv3 matching, as in 2D.

### Our interpretation

These explanations fit the results but were not tested separately.

- **Chained windows make VGGT drift.** Each window starts from a predicted position, so an error is never corrected. The growth of the 2D error with time fits this. VGGT is also weaker on points that move on their own (Step 1), which may explain why `juggle_5`, where the man moves, is harder in 2D than ADT over the same number of frames.
- **The untuned visibility rule probably hides good points.** Both scores must reach 0.5. We did not save the raw scores, so we cannot test another threshold without a new run.
- **D4RT's implicit camera differs from the real one**, as with VGGT. The focal lengths implied by its outputs are 11% (horizontal) and 14% (vertical) too long on `juggle_5`; on ADT, 5% too short and 13% too long.

### Limits

- **Two sequences.** The points of one video are not independent, so we give no confidence interval. A difference of 0.01 or 0.02 should not be interpreted.
- Our scores cannot be compared directly with those of the papers, which average over whole splits.
- D4RT results are for the community re-implementation. The paper reports 0.240 on ADT and 0.138 on Panoptic Studio without ground-truth intrinsics; our single ADT sequence is far below.
- The upper bound uses VGGT depth. Another depth source could change the ranking.

## Reproduce

```bash
python -m scripts.evaluate --task 3d --data data/tapvid3d --tracker <name> --subset configs/subsets/tapvid3d_test.txt
python -m scripts.make_3d_table                               # Q10 table
python -m scripts.make_3d_trajectories --sequence juggle_5    # Q9 figure
python -m scripts.analyze_q10                                 # diagnostics, from the saved predictions
```

The trackers are `lk_depth`, `dino_sim_depth`, `dino_cv_3d`, `lk_dino_depth`, `cotracker3_depth`, `vggt_3d`, `d4rt_stock` and `d4rt_dataset_k`, plus `cotracker3_depth_vggt_k` and `vggt_3d_vggt_k` for the ablation. On an 8 GB laptop GPU, `vggt_3d` and `d4rt_stock` take about 13 hours each on the ADT sequence; both resume after an interruption. `d4rt_dataset_k` reuses the predictions saved by `d4rt_stock` and takes less than a minute. The diagnostics need the files saved by these two runs and by the Q9 script.
