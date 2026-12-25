# DAVIS ground-truth review

`python -m scripts.review_davis_gt` exports a standalone HTML page from trusted local TAP-Vid RGB and ground truth. It never opens prediction files or runs a model. Generated pages must be Git-ignored and the command does not overwrite existing files.

From the project root (use a Python environment with NumPy and Pillow):

```bash
data/pilot_eval_env/bin/python -m scripts.review_davis_gt \
  --sequence car-shadow --start 0 --length 20 --suggest-motion \
  --output results/gt-review/car-shadow-0-19.html
xdg-open results/gt-review/car-shadow-0-19.html
```

The default is first-visible queries in the selected interval. Omit `--length` to review through the end of the video. To match the whole-video anchor diagnostic, omit `--length` and use `--query-points first-frame` from `--start 0`. To inspect an exact frozen selection, pass `--selection path/to/clip.npz` instead of sequence, start, length, and query options. Omit `--suggest-motion` for manual-only review.

1. Play the clip without the overlay to check camera motion. Select fixed, moving, or uncertain **for the interval**.
2. Turn the GT overlay on. Click a dot or select an original point ID (use the menu for clustered dots). An occluded point has no marker. Follow it through several frames and label what it is attached to: fixed in the world, independently moving, or uncertain. For independently moving points, record rigid, articulated, or uncertain. Don't label moving-camera background points as moving just because they change image coordinates.
3. For a clear label, name the object/part and mark at least two source frames where the GT point is visible. Use the same object ID for points on the same physical object or landmark; they are not independent examples. Write the reason, then click **Save point label**. Uncertain labels still need a reason. Unsaved points are not included.
4. **Download labels CSV** before closing. Save drafts/exports somewhere local, such as under ignored `results/`. If browser storage is enabled, saved labels also reload when reopening the same page in the same browser profile. Treat the CSV as the durable record.

The CSV joins labels by `clip_id` and original `point_id` and records source interval/stride, query mode/frame, camera motion, motion type, object ID, evidence frame numbers, and reason. Labels describe only that interval; they aren't automatically propagated to other clips. `car-shadow` is a workflow check from earlier exploration, not independent confirmation. Keep tracker outputs hidden when labeling new held-out clips. The reviewer doesn't select the final evaluation manifest or compute tracker scores.

## Automatic candidates

With `--suggest-motion`, the command writes a `*-motion-suggestions.csv` alongside the HTML automatically. The page colors GT markers by proposed fixed/moving/uncertain class. Select a point to see its residuals and evidence pairs, or use **Download suggestions CSV**. **Copy suggestion to draft** is not a confirmation: verify it and save it separately as a reviewed label. The camera result is a clip-level suggestion, not a measured pose. Rigid/articulated type and object assignment stay manual.

The automatic pass uses mutual SIFT matches with a 0.75 ratio test, capped per image cell, and a RANSAC background homography. It samples every second clip frame and the last frame, comparing pairs one or three steps apart on that sampled grid. The fit must have spatially distributed inliers and agree within 2 pixels on at least 60% of independent held-out matches (minimum eight agreeing matches in three source cells). A GT pair counts only if both observations are visible and near the transform's feature support in both frames. Residuals are in pixels on a 256×256 grid. A fixed vote requires residual ≤ max(1.75 px, 90th percentile of agreeing held-out residuals); a moving vote requires residual ≥ max(5 px, three times the fixed cutoff). We require at least three supported pairs and 75% agreement for a candidate. The camera is suggested fixed when at least 75% of accepted pairs have median background displacement ≤1 px and moving when at least half have displacement ≥2 px, with at least three accepted pairs. Otherwise we abstain.

This is an image-motion model, not world-motion ground truth. Parallax, low texture, dynamic foreground dominating the fit, or a moving point following the fitted image motion can fool it. Check the candidates before using them to define held-out groups. This first version uses no segmentation masks; do not infer a 3D rigidity label from its residuals.

### Export existing reviewers without recomputing suggestions

Earlier viewers kept the automatic suggestions inside the HTML only. The batch export reads those existing headers and skips the embedded RGB images. The 30-video combined CSV is already saved as `results/gt-review/davis-frame0-motion-suggestions.csv` (538 point candidates, validated against the saved query IDs and frame ranges). To create a fresh copy:

```bash
data/pilot_eval_env/bin/python -m scripts.export_davis_motion \
  --directory results/gt-review --pattern '*-full-auto.html' \
  --expect-subsets configs/subsets/davis_tuning.txt configs/subsets/davis_no_tuning.txt \
  --output results/gt-review/davis-frame0-motion-suggestions-copy.csv
```

This never reruns inference or uses tracker scores. Human-reviewed labels remain in your browser until you use **Download labels CSV**; they are not in the automatic export.

## Tracker results (after labeling)

The separate score export reads a saved prediction bundle, verifies it against DAVIS, then calls the unchanged scorer per point. Example for the existing full-video, frame-0 diagnostic:

```bash
data/pilot_eval_env/bin/python -m scripts.score_davis_points \
  --prediction results/vggt-davis-anchored-wGsxBx/car-shadow/anchored_w20/predictions.npz \
  --output results/gt-review/car-shadow-full-point-scores.csv
```

AJ/APD/OA are fractions. A point needs 10 GT-visible post-query targets for a performance label: high (APD ≥ .75), low (APD ≤ .25), otherwise middle. Fewer visible targets are `insufficient`. Match labels and scores by **clip ID, query mode, and original point ID**; do not join the 0–19 example page to whole-video scores. For a matching whole-video reviewer, omit `--length` and use `--query-points first-frame`.

## Analyze the whole-video run

Open [`davis_motion_analysis.ipynb`](../notebooks/vggt_exploration/davis_motion_analysis.ipynb) and run it top to bottom. It invokes the CPU evaluator in the configured `EVAL` environment, verifies the joined inputs against the source DAVIS archive, and presents tables, frame-offset graphs and GT reviewer links. No tracker inference runs. By default scratch CSVs are temporary; set `EXPORT_DIR` to a new Git-ignored directory to keep the CSVs and PNG figures. The equivalent terminal command is:

```bash
data/pilot_eval_env/bin/python -m scripts.analyze_davis_motion \
  --labels results/gt-review/davis-frame0-motion-suggestions.csv \
  --run results/vggt-davis-anchored-wGsxBx \
  --include-tuning --output results/gt-analysis/davis-frame0-all-videos
```

`points.csv` has joined point scores and visibility error counts; `groups.csv` has official pooled metrics by video and point-motion candidate; `summary.csv` gives equal-weight means and video counts for each group, overall and by camera candidate. Videos with a defined score for only one group contribute to that group's mean. `paired.csv` is a supplemental per-video table with within-video gaps where defined. The 10-GT-visible-target minimum is only for high/low flags.

`frame_groups.csv` contains per-video APD/AJ and target counts for all points, fixed candidates, and moving candidates at each frame offset. `frame_summary.csv` gives an equal-video mean and coverage count separately for each group and metric. Fixed and moving curves can use different video sets, so their difference is descriptive, not a within-video contrast. Uncertain motion candidates remain in the all-points curve. Late averages can change as videos end and points become occluded; dotted block boundaries are not evidence of a window effect.

The notebook defaults to all 30 videos, including five tuning videos. Set `INCLUDE_TUNING=False` (or omit `--include-tuning` in the CLI) for held-out summaries. This is a descriptive analysis of automatic candidates, not a rigid/articulated analysis or a final Q6 table.

### CoTracker3 control

The existing control is `results/davis-cotracker-control/`. `scripts.freeze_davis_control` verifies each source sample against its saved VGGT bundle before freezing the full RGB video and exact frame-0 queries. To reproduce the control (Bash, from `AML_project/`):

```bash
EVAL=data/pilot_eval_env/bin/python
MODEL=../vggt/venv/bin/python
SELECTIONS=data/selections/davis-frame0-control
CONTROL=results/davis-cotracker-control
"$EVAL" -m scripts.freeze_davis_control --vggt-run results/vggt-davis-anchored-wGsxBx --output "$SELECTIONS"
CPU=(); GPU=()
for CLIP in "$SELECTIONS"/*.npz; do
  case "${CLIP##*/}" in
    bmx-trees.npz|cows.npz|dog.npz|dogs-jump.npz|paragliding-launch.npz|parkour.npz|soapbox.npz) CPU+=("$CLIP") ;;
    *) GPU+=("$CLIP") ;;
  esac
done
"$EVAL" -m scripts.batch_2d --clips "${GPU[@]}" --output "$CONTROL" \
  --trackers cotracker3 --cotracker-modes standard-offline --device cuda --model-python "$MODEL"
"$EVAL" -m scripts.batch_2d --clips "${CPU[@]}" --output "$CONTROL" \
  --trackers cotracker3 --cotracker-modes standard-offline --device cpu --model-python "$MODEL"
```

The seven listed videos used CPU after CUDA allocation errors; the rest used GPU. Both used the same float32 offline checkpoint and full input sequences. Device is saved per video. The notebook reads the control by default. For the CLI add `--control-run results/davis-cotracker-control` and choose a new output directory. The added CSVs are `point_comparison.csv`, `group_comparison.csv`, `control_summary.csv`, and `frame_comparison.csv`. Comparisons pair the trackers on the same videos and targets **within each motion group**, but a video need not have both motion groups. Positive gaps are CoTracker3 minus VGGT, in percentage points.
