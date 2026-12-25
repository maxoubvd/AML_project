# Step 1A — Where stock VGGT loses 2D tracks

**Protocol.** Whole TAP-Vid DAVIS videos, using only annotated points visible in source frame 0. Both trackers receive the same frames and query coordinates; frames after the query are scored. Stock VGGT uses the original query as the anchor for every call (`w=20`, including the anchor; `vis × conf > 0.1`). CoTracker3 uses its standard offline checkpoint on the complete sequence. Of the 30 CoTracker3 videos, 23 ran on GPU and seven on CPU after CUDA allocation errors; no video was shortened or re-queried. The main table excludes the five videos used for visibility tuning. This is the [proposed frame-0 protocol](../configs/windows/davis_full_video_frame0_proposal.json), not an approved Q6 result.

## Q1 — Independently moving points are a particular weakness

The released VGGT tracking head was trained for correspondence across views of rigid scenes, not for following objects that move independently of their surroundings ([author clarification](https://github.com/facebookresearch/vggt/issues/48#issuecomment-2744611430)). Camera motion can shift both the background and an object in the image. A point on a car moving past the background violates the static-scene assumption even though the car is rigid. This motivates **fixed-world vs. independently moving points**, not an assumption that deformation causes the failure. The [paper’s Table 8](https://arxiv.org/pdf/2503.11651v1) measures a different tracker: CoTracker2 with a VGGT backbone, fine-tuned as a whole on Kubric.

The automatic labels are **candidates**, estimated from RGB background matches and GT tracks without using either tracker's scores. An image-space homography can confuse parallax with independent motion. Uncertain points stay in the all-points result and are not treated as moving. The examples below were chosen to illustrate observed failures, not to determine which videos enter the evaluation.

### Matched CoTracker3 comparison (25 non-tuning DAVIS videos)

| Points | Videos with defined APD | VGGT AJ / APD / OA (%) | CoTracker3 AJ / APD / OA (%) | CoTracker3 − VGGT APD (pp) |
| --- | ---: | ---: | ---: | ---: |
| All | 25 | 24.22 / 34.50 / 61.02 | 60.90 / 75.82 / 86.57 | +41.32 |
| Fixed candidates | 14 | 56.51 / 74.60 / 79.24 | 81.24 / 89.70 / 96.06 | +15.10 |
| Moving candidates | 17 | 8.89 / 11.39 / 47.30 | 50.77 / 70.21 / 79.52 | +58.82 |

Each cell averages per-video official metrics with equal video weights. Both trackers use identical inputs within each group. A video can contribute to one group without the other; the fixed and moving rows can therefore describe different sets of videos. As a secondary check, in the nine non-tuning videos where both groups have defined APD, CoTracker3's APD lead is larger on moving candidates in **all nine** (mean lead **64.34 pp** on moving vs. **10.06 pp** on fixed). This supports the hypothesis without establishing causation, and it does not distinguish rigid from articulated motion.

The [analysis notebook](../notebooks/vggt_exploration/davis_motion_analysis.ipynb) contains the per-point and frame-offset comparison; set `INCLUDE_TUNING=False` for the table above. The held-out [motion summary](../results/2d/vggt_vs_cotracker3_davis_frame0_motion.csv), [per-video group scores](../results/2d/vggt_vs_cotracker3_davis_frame0_per_video.csv), and [automatic candidates](../results/gt-review/davis-frame0-motion-suggestions.csv) are included for review. Both trackers' localization is worse on moving candidates, but VGGT loses considerably more accuracy. Its decline can begin well inside the first block; block boundaries are not required to explain the failures below.

## Q2 — Three scored failure examples

All examples are non-tuning videos. Each figure shows a few original source frames, with green circles for visible GT, magenta crosses for VGGT (a dashed ring indicates a predicted occlusion), and cyan squares for points CoTracker3 marks visible. When GT marks the point occluded, no GT location is drawn. **Printed metrics are for each named point over all eligible post-query frames of the full video**, not just the frames shown. APD measures location accuracy only where GT is visible, regardless of the tracker’s predicted visibility.

| Figure and point | Scored frame range | VGGT AJ / APD / OA (%) | CoTracker3 AJ / APD / OA (%) |
| --- | --- | ---: | ---: |
| [1. car-shadow](../results/gt-analysis/q2-vggt/01-car-shadow.png), moving car body, ID **0** | 1–39 | 1.97 / 2.56 / 35.90 | 90.43 / 98.97 / 92.31 |
| Same clip, fixed roadside post, ID **14** | 1–39 | 73.17 / 77.42 / 100.00 | 96.77 / 100.00 / 97.44 |
| [2. dance-twirl](../results/gt-analysis/q2-vggt/02-dance-twirl.png), dancer, ID **8** | 1–89 | 1.01 / 1.10 / 28.09 | 30.35 / 74.52 / 49.44 |
| [3. breakdance](../results/gt-analysis/q2-vggt/03-breakdance.png), background spectator area, ID **14** | 1–83 | 22.08 / 92.00 / 25.30 | 94.78 / 97.00 / 100.00 |

1. **`car-shadow`: wrong location, then false occlusion.** The car point is on the car body, while the roadside post is fixed in the world and shifts in the image as the camera pans. At frame 4 VGGT already tracks the wrong position on the car. At frame 19 it marks the car point occluded while GT still shows it; the predicted coordinate is far from the car. The post remains accurately located in the shown later frames. The contrast is visible on the same input frames, without needing a deforming object. VGGT missed visibility on 25 of the 39 visible car targets.
2. **`dance-twirl`: drift begins before the first block boundary.** Point 8 is on the dancer near her head. VGGT’s visible prediction is already off by about 14.4 pixels on the evaluator's 256×256 grid at frame 3. At frame 7 VGGT calls it occluded while visible in GT. At frame 20 the new anchored block still places the point far from the dancer. VGGT missed visibility on 64 of 73 visible targets. CoTracker3 locates it much more accurately, although it also misclassifies visibility; this is not evidence that articulation specifically caused the gap.
3. **`breakdance`: false visibility, not primarily bad visible-frame localization.** VGGT locates point 14 accurately when it is visible, including the example at frame 19. At frames 27 and 42, GT marks the point occluded, but VGGT still reports a visible location. It did this on **62 of 63** GT-occluded targets. The high APD and much lower AJ/OA distinguish this visibility failure from the localization failures above.

## Reproduce the shared scores

The shared evaluator produced the held-out [VGGT](../results/2d/vggt_davis_frame0_heldout.csv) and [CoTracker3](../results/2d/cotracker3_davis_frame0_heldout.csv) all-point CSVs. From `AML_project/`, the following commands validate and score the saved prediction bundles, without inference:

```bash
EVAL=data/pilot_eval_env/bin/python
DAVIS=data/tapvid_davis/tapvid_davis/tapvid_davis.pkl
MANIFEST=configs/windows/davis_full_video_frame0_proposal.json
SUBSET=configs/subsets/davis_no_tuning.txt
OUT=$(mktemp -d results/davis-frame0-rescore-XXXXXX)

"$EVAL" -m scripts.evaluate --task 2d --data "$DAVIS" --windows "$MANIFEST" --subset "$SUBSET" \
  --tracker vggt --predictions-dir results/vggt-davis-anchored-wGsxBx --output "$OUT/vggt.csv"
"$EVAL" -m scripts.evaluate --task 2d --data "$DAVIS" --windows "$MANIFEST" --subset "$SUBSET" \
  --tracker cotracker3 --predictions-dir results/davis-cotracker-control --output "$OUT/cotracker3.csv"
```

For new inference, omit `--predictions-dir` and use an environment with the evaluation and tracker dependencies installed. Every Q6 tracker must use the same manifest and subset. The other Q6 rows are not part of this comparison.

## Reproduce the figures

From `AML_project/`, with the frozen inputs and saved tracker runs described in the [GT review instructions](davis_gt_review.md#cotracker3-control):

```bash
data/pilot_eval_env/bin/python -m scripts.render_vggt_q2 \
  --output results/gt-analysis/q2-vggt-reproduced
```

The command verifies source frame IDs, query IDs, locations and GT against both saved prediction bundles. It runs only the CPU scorer and writes three PNGs and a per-point `scores.csv` to a new Git-ignored directory. Only the three final figures and their score CSV are included; the input images in the frozen selections, raw predictions, and generated HTML viewers are not published. No inference is needed to reproduce them. If the team retains first-visible queries for Q6, reevaluate that protocol separately; don't relabel this frame-0 table as Q6.
