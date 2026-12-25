# Stock VGGT 2D tracking: experiments and reproduction

## Question and scope

Can the **released VGGT-1B tracking head** follow fixed landmarks through camera motion, and does it fail more often on independently moving points? We test this on real TAP-Vid DAVIS RGB and annotated positions and visibility. Compare fixed landmarks with moving rigid objects first; whether articulation adds a further penalty is a separate question. 2D image displacement alone does not distinguish these cases.

This is **not a reproduction of Table 8** of the [VGGT paper](https://arxiv.org/pdf/2503.11651v1). The released head was trained for rigid scenes seen from different views ([author clarification](https://github.com/facebookresearch/vggt/issues/48#issuecomment-2744611430)). The paper’s 64.7% DAVIS AJ was for a CoTracker2 tracker with a VGGT feature backbone, fine-tuned as a whole on Kubric; the standalone CoTracker2 baseline scored 61.8%. We used stock `facebook/VGGT-1B/model.pt`, not those hybrid weights.

Three protocols have different purposes:

| Protocol | Evaluation input and queries | Purpose |
|---|---|---|
| Historical batch | 134 clips covering 30 videos; first-visible query **within each clip** | Exploratory VGGT vs CoTracker3 comparison |
| Whole-video diagnostic | Full videos; **only points visible in source frame 0**, each queried once | Compare inference policies and inspect per-point behavior |
| Final Q6 (pending team decision) | The review asks for **first-visible** queries. The [whole-video frame-0 manifest](../configs/windows/davis_full_video_frame0_proposal.json) proposes using the saved diagnostic protocol instead. | Compare VGGT, D4RT, and all 2D baselines on identical inputs |

**An evaluation clip is not a GPU window.** All methods evaluated from a manifest see the same clip and queries. VGGT’s internal `w` is the maximum total frames per model call, including the reference frame. The adapter returns original-image pixel positions. The unchanged official TAP-Vid scorer evaluates at 256×256: **AJ** combines accurate localization and visibility, **APD** measures localization on GT-visible targets regardless of predicted visibility, and **OA** measures visibility accuracy. Query frames and earlier frames do not count in query-first scoring. CSV values are fractions; tables below are percentages.

## Local setup

Run commands from the `AML_project/` root in Bash. These variables reflect the existing local environments (see the [project README](../README.md) for setup):

```bash
EVAL=data/pilot_eval_env/bin/python
MODEL=../vggt/venv/bin/python
DAVIS=data/tapvid_davis/tapvid_davis/tapvid_davis.pkl
export VGGT_ROOT="$(cd ../vggt && pwd)"   # omit if the model environment already imports vggt
```

The evaluator runs on CPU, and the isolated model worker uses PyTorch and the requested device. By default weights are read from PyTorch Hub’s `checkpoints/model.pt` (normally `~/.cache/torch/hub/checkpoints/model.pt`); `VGGT_CHECKPOINT` overrides it. The adapter does not download weights. The verified checkpoint SHA-256 is `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`.

Keep raw runs and exported HTML in **Git-ignored `results/`**; frozen RGB inputs belong in ignored `data/`. The tracked historical CSV is an explicit exception. Use fresh output directories for new runs. `scripts/compare_vggt_anchors.py`, `src/tracking/vggt_chained.py`, and the chained tests are **local-only** through `.git/info/exclude`: the commands using them work in the experiment checkout, not in a fresh clone that lacks those files. Chaining is not part of the shared tracker or Q6.

## 1. Historical short-clip batch

The sampler used up to **20 consecutive frames**, frame stride **1**, window starts **15 frames apart** (five-frame overlap), and an unpadded shorter final clip where needed. For example, `judo` used frames 0–19 and 15–33. Each eligible point was queried at first visibility **inside the clip**. Stock VGGT ran on each query group's full suffix with historical visibility `vis > 0.5`. The reported CoTracker3 control uses the matching forward query groups; the archive also records other CoTracker3 modes.

| Matched mode | AJ | APD | OA |
|---|---:|---:|---:|
| VGGT | 30.02 | 43.30 | 65.50 |
| CoTracker3 | 74.35 | 85.53 | 91.77 |

These are means **within each video over its windows, then equally across 30 videos**. They include the five tuning videos and are not held-out or full-video leaderboard results. Table: [`results/2d/vggt_vs_cotracker3_davis_windows.csv`](../results/2d/vggt_vs_cotracker3_davis_windows.csv).

```bash
# Preview the historical sampling recipe; append --freeze-dir data/selections/NEW to freeze.
"$EVAL" -m scripts.plan_davis_windows --data "$DAVIS" \
  --frame-length 20 --overlap 5 --query-points first-visible

# Verify existing scores and frozen inputs without new inference or writes.
"$EVAL" -m scripts.batch_2d --clips data/selections/my_selection \
  --output results/my_batch --vggt-window-size full \
  --vggt-visibility-rule vis --vggt-visibility-threshold 0.5 \
  --cotracker-modes matched standard-offline suffix-all whole-group --dry-run
```

Use a new output directory and omit `--dry-run` to run a fresh batch. The old prediction files saved Boolean visibility, so they cannot be rescored with the tuned `vis × conf` rule. The current `w=20` and a full suffix are the same inference input on clips of at most 20 frames, but the **visibility rule is different**.

**Example (`car-shadow`, frames 0–19):** on the same saved predictions, the 15 manually reviewed fixed roadside-post points got VGGT **33.36 AJ / 81.49 APD / 69.12 OA**; the five moving-car points got **3.63 / 4.00 / 20.00**. CoTracker3 got **86.59 / 96.72 / 95.79** and **100.00 / 100.00 / 100.00**, respectively. The post moved farther in the image than the selected car points; repeating its original coordinates gave **16.42 APD**. This motivates the fixed-vs-moving hypothesis, not a population-wide conclusion. The 15 points are on one landmark, not 15 independent objects.

## 2. Visibility tuning and frozen default

On the five videos in `configs/subsets/davis_tuning.txt` (`camel`, `cows`, `horsejump-high`, `bike-packing`, `india`), use full videos with **first-visible queries** and fixed anchors, `w=20`. Run VGGT once per block, then score both `vis > τ` and `vis × conf > τ` at `τ = 0.1, …, 0.9` using the same coordinates. Select by mean per-video AJ. The winner was **`vis × conf > 0.1`** (14.2098 AJ vs 14.1991 with the historical rule; both 21.7234 APD). This tiny gain is a selection result, not evidence of a meaningful accuracy improvement. The shared VGGT defaults are now **fixed anchor, `w=20`, and `vis × conf > 0.1`**.

```bash
# Read the existing ranking without rerunning anything (this CSV is not in git yet).
head -n 6 results/2d/tuning/vggt_grid.csv

# Run model workers on the five tuning videos into a NEW cache.
"$EVAL" -m scripts.tune --tracker vggt --data "$DAVIS" \
  --subset configs/subsets/davis_tuning.txt --vggt-window-size 20 \
  --model-python "$MODEL" --raw-cache results/2d/tuning/vggt_raw_w20_new
```

For rescoring only, run the tuner with `--reuse-raw --raw-cache results/2d/tuning/vggt_raw_w20`. The tuner verifies the cache, skips GPU inference, and writes the ranking to `results/2d/tuning/vggt_grid.csv`; this updates the CSV but not the cache or model defaults. Exclude these five videos from held-out summaries.

## 3. Whole-video anchor and context checks

Use the same frame-0 points and score the same entire video in each run. **Fixed-anchor** `w=2` calls `[0,1]`, `[0,2]`, …; `w=20` calls `[0–19]`, `[0,20–38]`, … . **Chained** `w=2` calls `[0,1]`, `[1,2]`, …; `w=20` calls `[0–19]`, `[19–38]`, … . Chaining relays the prediction at the last frame of the previous block, even if it is marked invisible, provided the coordinate is finite and in crop. An invalid relay counts as missed thereafter; it does not drop the point from scoring or reset to GT. Fixed-anchor `w=2` is pairwise correspondence, not continuous tracking.

| Full video | Fixed `w=2` AJ / APD | Fixed `w=20` AJ / APD | Chained `w=2` AJ / APD | Chained `w=20` AJ / APD |
|---|---:|---:|---:|---:|
| `car-shadow` | 28.86 / 42.72 | 36.70 / 43.04 | 4.57 / 9.77 | 28.64 / 38.37 |
| `judo` | 26.34 / 49.21 | 31.57 / 47.85 | 25.69 / 47.51 | 27.23 / 47.55 |
| `drift-straight` | 50.08 / 65.71 | 49.51 / 64.40 | 30.68 / 45.33 | 44.14 / 64.84 |

Fixed anchors won on AJ over chaining at the same size in these tests. **`w=20` was not always better than `w=2`.** On `car-shadow`, fixed-anchor APD was nearly the same at both sizes, but in frames 1–19 the pairwise run marked 153 of 166 GT-occluded targets as visible vs 11 at `w=20`. This is a trade-off under the same visibility rule, which was tuned at `w=20`. We kept `w=20` as a reliable GPU default, not as a proven optimum.

```bash
# Fresh anchor-policy comparison on one whole video. Use the local runner.
CHECK=$(mktemp -d results/vggt-anchor-check-XXXXXX)
"$EVAL" -m scripts.compare_vggt_anchors --data "$DAVIS" --sequence car-shadow \
  --methods anchored chained --window-sizes 2 20 --device cuda \
  --model-python "$MODEL" --output "$CHECK/car-shadow"
```

Saved comparisons: `results/vggt-anchor-pairs-9Y34hV/car-shadow/`, `results/vggt-anchor-smoke-dA0iek/car-shadow/`, and `results/vggt-anchor-validation-Kvlirq/` (`judo`, `drift-straight`). Each saves AJ/APD/OA, raw scores, and point predictions.

**CPU full-context control.** On `horsejump-high` (50 frames, 25 first-visible queries, historical `vis > 0.5`), `w=20` gave **5.38 AJ / 8.56 APD / 19.21 OA**, and full-suffix inference gave **1.12 / 1.28 / 9.27**. `full` is one uninterrupted suffix per query-time group, not one call for points with different query times. Removing block boundaries did not fix that video; this does not prove that `w=20` is always better. CPU avoids the VRAM limit but is slow and still limited by system RAM.

```bash
CHECK=$(mktemp -d results/vggt-cpu-full-video-XXXXXX)
for W in 20 full; do
  "$EVAL" -m scripts.pilot_2d --data "$DAVIS" --sequence horsejump-high --start 0 --length 50 \
    --trackers vggt --device cpu --model-python "$MODEL" --vggt-window-size "$W" \
    --vggt-visibility-rule vis --vggt-visibility-threshold 0.5 \
    --output "$CHECK/horsejump-high_w$W" || break
done
```

Existing CPU comparison: `results/vggt-cpu-full-video-pJ8nIn/`.

## 4. Complete DAVIS diagnostic (fixed anchor, `w=20`)

**All 30 videos finished** in `results/vggt-davis-anchored-wGsxBx/`. These are **frame-0-only queries**, unlike the visibility tuning protocol. Each video has `scores.csv`, `anchored_w20/predictions.npz` (including exact queries, frame/point IDs, Boolean visibility and GT), and `anchored_w20/raw.npz` (including raw `vis`/`conf`). No rerun is needed to analyze these predictions.

| Videos | AJ | APD | OA |
|---|---:|---:|---:|
| All 30 | 22.61 | 32.43 | 58.69 |
| Non-tuning 25 | 24.22 | 34.50 | 61.02 |

Both rows give equal weight to each video. Neither row is a Q6 result or directly comparable to the 134-window batch: fresh clip queries, scored targets, and visibility rules differ.

The [proposed manifest](../configs/windows/davis_full_video_frame0_proposal.json) lists these exact 30 inputs: one complete clip per video, zero-based start 0, actual length, and stride 1. It marks the five tuning videos separately; `held-out` corresponds to `configs/subsets/davis_no_tuning.txt`. `first-frame` selects every GT point visible at frame 0, preserving the original point IDs; the scorer evaluates later frames even when the point becomes occluded. No queries were dropped for VGGT's crop. VGGT's `w=20` is a model setting, not a cut in the manifest.

The shared evaluator now consumes the proposal through `--windows`. Pass `--subset configs/subsets/davis_no_tuning.txt` to exclude tuning; the manifest's `split` fields are descriptive and the loader does not filter them implicitly. The [Step 1A report](vggt_step1_findings.md#reproduce-the-shared-scores) shows commands for either new inference or exact saved-bundle scoring. The held-out VGGT and CoTracker3 CSVs were reproduced by the shared evaluator without rerunning inference. If the team retains first-visible queries for Q6, later-appearing points must be included and the frame-0 scores cannot be reused as those results.

```bash
# Reproduce only if a fresh run is needed; stdout prints the output path.
RUN=$(mktemp -d results/vggt-davis-anchored-XXXXXX)
printf 'Output: %s\n' "$RUN"
while IFS= read -r VIDEO; do
  "$EVAL" -m scripts.compare_vggt_anchors --data "$DAVIS" --sequence "$VIDEO" \
    --methods anchored --window-sizes 20 --device cuda --model-python "$MODEL" \
    --output "$RUN/$VIDEO" || break
done < <(sort -u configs/subsets/davis_tuning.txt configs/subsets/davis_no_tuning.txt)
```

Completed videos are saved immediately. On interruption, keep them and rerun only missing or incomplete jobs, using a fresh path for a partial job rather than overwriting it.

## 5. GT-only motion suggestions and per-point scores

The [review tool](davis_gt_review.md) estimates a background transform from RGB features and measures each GT track’s residual, with held-out fit checks and an explicit `uncertain` option. **These are motion candidates, not 3D ground truth.** Parallax or a moving object dominating the image can fool the fit. Review what the dot is attached to with predictions hidden. Record camera motion separately. Rigid/articulated type and object ID are manual; no deformation class is used.

All 30 full-video HTML viewers now exist in `results/gt-review/` (about 1.4 GiB). The combined recovery export is `results/gt-review/davis-frame0-motion-suggestions.csv`: 538 automatic point candidates with exact frame ranges, policies and point IDs checked against the saved runs. See the [GT review instructions](davis_gt_review.md#export-existing-reviewers-without-recomputing-suggestions) for the recovery command. Newly generated viewers also get a CSV sidecar automatically with `--suggest-motion`. The proxy recovered all 15 previously reviewed post points and five reviewed car points in the `car-shadow` 0–19 example. That is a sanity check, not validation across DAVIS. Frame/point IDs and frame-0 coordinates in the `dance-twirl` viewer were checked against the exact saved VGGT input.

```bash
# Open an existing viewer (no tracker scores inside it).
xdg-open results/gt-review/dance-twirl-full-auto.html

# Regenerate missing whole-video viewers only. This is CPU RGB/GT processing.
while IFS= read -r VIDEO; do
  PAGE="results/gt-review/${VIDEO}-full-auto.html"
  if [[ -f "$PAGE" ]]; then continue; fi
  "$EVAL" -m scripts.review_davis_gt --data "$DAVIS" --sequence "$VIDEO" \
    --query-points first-frame --suggest-motion --output "$PAGE" || break
done < <(sort -u configs/subsets/davis_tuning.txt configs/subsets/davis_no_tuning.txt)

# AFTER freezing labels, score one saved video point-by-point without inference.
"$EVAL" -m scripts.score_davis_points --data "$DAVIS" \
  --prediction results/vggt-davis-anchored-wGsxBx/judo/anchored_w20/predictions.npz \
  --output results/gt-review/judo-full-point-scores.csv
```

Separate per-point CSVs already exist for `car-shadow` and `dance-twirl`. Points with at least 10 GT-visible post-query targets are **high** when APD ≥ .75, **low** when APD ≤ .25, otherwise **middle**; fewer observations are **insufficient**. These flags are for diagnosis, not selection of final clips. Join **reviewed** labels and scores by **clip ID, query mode, and original point ID**, with matching frame coverage. A 20-frame reviewer does not match the whole-video score export.

To compare difficulty and motion candidates across the saved run, use the [DAVIS motion analysis notebook](../notebooks/vggt_exploration/davis_motion_analysis.ipynb). It scores all points from saved predictions, reports held-out within-video gaps and camera strata, and can write Git-ignored CSVs. This is a whole-video diagnostic; see the [analysis instructions](davis_gt_review.md#analyze-the-whole-video-run) for the thresholds and terminal equivalent.

See [Step 1A findings and scored Q2 examples](vggt_step1_findings.md) for the matched CoTracker3 comparison and three failure figures on the saved diagnostic protocol.

## 6. What remains for PR 2 / Q6

1. Review candidates from non-tuning videos with predictions hidden; choose clips with adequate fixed and independently moving GT coverage. Track image displacement and visibility coverage separately, and do not treat clustered dots on one object as independent examples.
2. Confirm the shared protocol with the team. If they accept the proposed full-video frame-0 manifest, use its held-out entries. Otherwise publish a manifest for the actual first-visible evaluation inputs. In either case, check every query against VGGT’s native crop; the wrapper errors on out-of-crop queries, and VGGT must not silently get fewer points than other trackers.
3. Run the remaining Q6 models on the agreed manifest inputs with the shared evaluator. Report the all-points AJ/APD/OA table separately from the fixed-versus-moving analysis. The saved frame-0 diagnostic already has a matched CoTracker3 comparison and three scored overlays. If the team retains first-visible queries for Q6, do not mix the resulting scores with the frame-0 diagnostic. Confirm whether the older affine-residual requirement is deferred or retained as a secondary analysis.

The manifest above is a proposal, not an approved Q6 protocol. No confirmed cross-dataset motion labels or final Q6 table are claimed in this note. RGB-Stacking is a possible follow-up, not part of these runs.
