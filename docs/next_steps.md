# Next steps (updated on 2026-12-29)

## Decisions in force

This list is the reference. If another page says something else, this one is right and the other page is out of date.

| Topic | Decision | Agreed on | Details |
|---|---|---|---|
| Q6 protocol | Full DAVIS videos, first-visible queries, the 25 videos of `davis_no_tuning.txt`, for every row. No evaluation on windows for Q6 | 2026-12-26 | [below](#q6-protocol-agreed-on-2026-12-26) |
| VGGT in 2D | One tracker, `VGGTTracker2D`: 20 frames per call including the query frame, every call anchored on the query frame, visible when `vis × conf > 0.1` | merged on 2026-12-25 (#14) | [step2_analysis.md](../results/step2_analysis.md) |
| D4RT row of Q6 | `d4rt_stock` (same weights as `d4rt`, less memory) | merged on 2026-12-25 (#18) | [step2_analysis.md](../results/step2_analysis.md) |
| Intrinsics in 3D | Lift with the **dataset** intrinsics by default. Lifting with VGGT's predicted intrinsics is an ablation row (`*_vggt_k`) | 2026-12-22 | [intrinsics_diagnosis.md](../results/3d/intrinsics_diagnosis.md) |
| Depth source in 3D | VGGT depth for every "2D tracker + depth" row | 2026-12-11 | [depth_lifting_q7.md](../results/depth_lifting_q7.md) |
| D4RT rows of Q10 | Two rows: `d4rt_stock` (native 3D output, no dataset intrinsics) and `d4rt_dataset_k` (its own 2D output and depth, lifted with the dataset intrinsics like the baselines) | 2026-12-29 | [step3_analysis.md](../results/step3_analysis.md) |
| Order of the remaining work | Step 3, then the repo clean-up, then the report | 2026-12-27 | next section |

## What is left

| Task | Questions | Who | Notes |
|---|---|---|---|
| Review the 3D work merged in PR #16 and [step3_analysis.md](../results/step3_analysis.md) | Q7–Q10 | Mohammadreza | all runs are done: `results/3d/table.csv` has no pending row |
| Commit `results/2d/tuning/vggt_grid.csv` | Q3 | Paul | cited as the source of the VGGT visibility rule |
| Commit `scripts/compare_vggt_anchors.py` and `src/tracking/vggt_chained.py`, or mark their results as not reproducible | Q1 | Paul | they produced the 30-video run and the anchor/chaining table |
| **Clean up the repo**, before the report | all | team | dead code (ask the author before deleting a file), bug check, assignment checked point by point, run from a fresh clone, docs up to date |
| Report | all | team | after the clean-up |

## Q6 protocol (agreed on 2026-12-26)

One table, one protocol: **full DAVIS videos, first-visible queries, the 25 videos of `davis_no_tuning.txt`**. All nine rows of `results/2d/table.csv` are scored this way; `VGGTTracker2D` covers full videos with windows anchored on the query. With this protocol the baselines do not need a rerun on short windows (the former "PR B").

Paul's Step 1A scores use another protocol (only points visible in frame 0) for both VGGT and CoTracker3. They answer Q1 and Q2 and must not be mixed with the Q6 table.

## Open technical points

- **Not decided yet, proposal: state the difference in the report** (2026-12-27, waiting for the team). `src/tracking/vggt_3d.py` still has its own 2D tracking (8-frame chained windows) instead of `VGGTTracker2D`. The VGGT rows of Q6 and Q10 then do not measure the same tracker. Either unify them, which means running VGGT 3D again on both sequences, or state the difference in the report. `VGGTTracker2D` rejects queries outside the image, which `juggle_5` has, so it needs a rule for them first.
- The depth cache (`src/models/depth/cache.py`) is keyed by estimator and sequence only. Delete the cached file after changing the estimator's settings.

---

# Original plan (2026-12-10, kept for reference)

The statuses below are those of the time. This plan was sent to the team on 2026-12-10, and Paul and Mohammadreza agreed to it. It complements [README.md](README.md) (branches and specs) and the code review of `exp/vggt_non_rigid` that was sent to Paul. The section numbers §1 to §5 below refer to that review.

## Why this plan

Two problems block the Step 2 and Step 3 tables:

1. **There are two different VGGT 2D trackers.** Paul's `src/tracking/vggt.py` (on `exp/vggt_non_rigid`) and the 2D part of Mohammadreza's `src/tracking/vggt_3d.py` (on `feat/depth-lifting`) differ in two ways:

   | | Paul | Mohammadreza |
   |---|---|---|
   | Windows | one VGGT pass from the query frame to the end of the clip; works only on short clips (6–20 frames) | 8-frame windows with a 2-frame overlap, each window restarting from the position predicted by the previous one |
   | Visibility | `vis > 0.5` | `vis ≥ 0.5 and conf ≥ 0.5` |

   The Q6 (2D) and Q7/Q8 (3D) rows for VGGT would therefore not measure the same tracker. The chained windows are also the most likely cause of the low end-to-end VGGT 3D score on Juggle: 3D-AJ 0.015, against 0.185 for the GT-2D upper bound. Over about 25 relays, errors accumulate, and the query's appearance is re-read at a predicted, possibly wrong or occluded, location. This is our inference and has not been checked yet.

2. **The 2D rows are not evaluated under the same protocol.** VGGT only runs on short windows, while the baselines were scored on full videos. Q6 needs every row on the same frames.

The fix is a single shared VGGT 2D tracker, a single window protocol for all of Q6, and `scripts/evaluate.py` from `main` as the only evaluation script in every branch.

## Order of the PRs into main

Already in `main`: #3 (evaluation framework), #4 and #8 (depth lifting, Q7), #6 (2D baselines, Q4), #7 (official TAPVid-3D queries), #5 (D4RT Step 1, Q1/Q2), #9 (CoTracker3 on full videos, Q4).

| # | PR | Branch | Owner | Waits for | Status |
|---|---|---|---|---|---|
| 1 | D4RT Step 1 (Q1, Q2) | `feat/step1-d4rt` | Mohammadreza | — | merged as #5 |
| 2 | **PR A:** CoTracker3 on full videos, plan update, cleanup | `feat/2d-baselines-eval` | Maxime | — | merged as #9 |
| 3 | **PR 1:** shared VGGT 2D tracker | `exp/vggt_non_rigid` | Paul | — | to do, **blocks the most work** |
| 4 | **PR 2:** window file, subsets, Step 1 deliverables | `exp/vggt_non_rigid` | Paul | 3 | to do |
| 5 | VGGT 3D and the "2D tracker + depth" baselines (Q8–Q10) | `feat/3d-tracking` | Mohammadreza (VGGT 3D), baselines TBD | 3 | to do, in parallel with 4 |
| 6 | **PR B:** baselines and CoTracker3 on the windows and subsets | new branch from `main` | Maxime | 4 | to do |
| 7 | D4RT in 2D and the Q6 table (Q3, Q5, Q6) | `feat/2d-models` | Alexis | 4 and 6 (Q6 table only) | to do; D4RT 2D can start now |
| 8 | Extension (Q11–Q14) | `feat/extension` | team | 5 and 7 | to do |

In short: what waits for nothing goes now (1, 2); PR 1 of Paul unblocks the 3D work (5); PR 2 of Paul unblocks everything that uses the windows (6, then the Q6 table in 7).

## The shared VGGT 2D tracker

It lives in `src/tracking/vggt.py` as `VGGTTracker2D` and is registered as `"vggt"` in `TRACKERS["2d"]`.

**Windows anchored on the query frame.** VGGT's tracking head reads the query's appearance in the first frame of its input. For each query frame `t_q`, each window is therefore the query frame followed by the next chunk of `w - 1` frames:

```
[t_q, t_q+1, ..., t_q+w-1]
[t_q, t_q+w, ..., t_q+2w-2]
...
```

Consecutive chunks do not need to overlap, because every window is anchored on the real query frame, so no error carries over from one window to the next. On a clip shorter than `w`, the result must be identical to Paul's current wrapper. That is the regression check.

**Backward tracking.** DAVIS uses query-first, so the frames before `t_q` are not scored. TAPVid-3D official queries can be in the middle of the video, though, and every frame is scored. The tracker must also support backward windows, `[t_q, t_q-1, ..., t_q-w+1]` and so on. VGGT makes no assumption about frame order, so this is the same code with reversed indices.

**Window length `w`.** It is a constructor argument, bounded by GPU memory (6 GB on our laptops, 15 GB on a Colab T4). Alexis is currently measuring the effect of the window size on VGGT, and his result sets the default value.

**Visibility.** The tracker exposes the raw `vis` and `conf` scores, and the rule is a parameter (`vis > τ`, or `vis·conf > τ`). The rule and `τ` are chosen by AJ on `configs/subsets/davis_tuning.txt` with `scripts/tune.py`, like the baselines. One inference pass is enough: the raw scores are stored and the thresholds applied afterwards. The chosen values become the class defaults.

## Steps per branch

### `exp/vggt_non_rigid`: Paul

**Combined draft:** The branch proposes delivering the shared VGGT tracker and Step 1A together, using the [whole-video frame-0 manifest](../configs/windows/davis_full_video_frame0_proposal.json) and a fixed-world vs. independently moving point contrast in place of the older rigidity split. The [Step 1A findings](vggt_step1_findings.md) include the 25-video held-out comparison and three scored examples. The Q6 handoff still requires the team to use the same manifest and query policy for all rows; the old first-visible results are not interchangeable. The checklist below describes the original review and PR split.

**PR 1: shared tracker (§1 to §3 of the review)**

- [ ] §1: merge `origin/main`. For `scripts/evaluate.py`, keep the version from `main`, then re-add only the registry line `"vggt": _vggt` and, if needed, a generic `--windows` argument passed to `load_tapvid`.
- [ ] §1: check the shared files. `lk` on `davis_no_tuning.txt` must give AJ 0.351, `gt` on `davis_test.txt` must give AJ = OA = 1.0, and `base.py` must have no import from `src.tracking.comparison`.
- [ ] §2: cleanup (dataset archive files, timestamped runs, `.gitignore` revert, notebook outputs, pilot scripts).
- [ ] §3: wrapper based on the pip-installed `vggt` package. `configure_device`, `load_memory_efficient` and `preprocess_frames` move into `src/models/vggt_utils.py`.
- [ ] New: windows anchored on the query frame, forward and backward (see above).
- [ ] New: visibility rule as a parameter, tuned on `davis_tuning.txt`.
- [ ] Open a PR into `main`.

**PR 2: Step 1 deliverables (§4 and §5 of the review)**

- [ ] §4: window file in `configs/windows/`, and the window protocol documented in the README.
- [ ] §5: rigidity score, correlations with VGGT AJ and with the CoTracker3 − VGGT gap, the subsets, the VGGT vs CoTracker3 table from `scripts/evaluate.py`, and 3 qualitative examples.
- [ ] Open a PR into `main`.

### `feat/depth-lifting` (PR #8): Mohammadreza

- [x] In `results/depth_lifting_q7.md`, mark the Juggle end-to-end result (3D-AJ 0.015) as coming from the old chained-window version, to be replaced.
- [x] In `vggt_3d.py`, remove the `camera_to_world` → `world_to_camera` round trip. It uses the same poses both ways, so it does nothing.
- [x] Merge (2026-12-10). The lifting code and the GT-2D upper bounds do not depend on the 2D tracker.

Alexis is currently studying the VGGT window size on this branch. Either he finishes before the merge, or he moves to his own branch from `main` after it, so that PR #8 is not held back.

### `feat/step1-d4rt` (PR #5): Mohammadreza

- [x] Rule out a pipeline bug before any conclusion. Open-D4RT gets 2.6% 3D-AJ on the three DriveTrack clips (one at 0.00%), against 25.7% in Table 4 of the paper. Things to check:
  - the coordinate frame of the predictions against the GT (camera or world);
  - the intrinsics passed to the model;
  - the query normalization `x/(W-1)`, `y/(H-1)` and the aspect ratio.
- [x] Only then defend the jitter argument for Q1. With a 3D-AJ close to 0, the measured jitter mostly reflects a wrong prediction, not a temporal instability of D4RT.
- [x] Condense `results/step1_analysis.md` so it can go into the report.
- [x] Merged (2026-12-11). The audit found no pipeline bug, but the gap with the paper remains unexplained (see `results/step1_analysis.md`).

### `feat/3d-tracking` (Q8–Q10): Mohammadreza for VGGT 3D, the rest has no owner yet

After PR 1 of `exp/vggt_non_rigid` is merged:

- [ ] `VGGT3DTracker` calls `VGGTTracker2D` and only adds the lifting to 3D (cached VGGT depth, intrinsics and poses). `_track_window` and `_track_path` are deleted.
- [ ] Keep a simple cache of the 2D tracks per sample, or per query group if a Colab session is too short to finish one sample.
- [ ] Diagnosis on Juggle: 2D AJ of the old tracks against the new ones (GT 2D = projection of the GT 3D tracks), then the new 3D-AJ, compared with the 0.185 upper bound.
- [ ] Rerun Juggle, then Apartment, and update `results/depth_lifting_q7.md`.
- [ ] **No owner:** the 5 baselines of the form "2D tracker + depth + camera poses" ([3d_tracking_spec.md](3d_tracking_spec.md)).

### `feat/2d-baselines-eval`: Maxime

`feat/2d-baselines` is merged (PR #6). The remaining baseline work (Q4) is split into two PRs so that the first one does not wait for Paul.

**PR A (`feat/2d-baselines-eval`), now:**

- [x] CoTracker3 on `davis_no_tuning.txt` and `davis_test.txt` (full videos): AJ 0.607 on `davis_no_tuning`.
- [x] This plan updated with the PR order; stray `zippp/` folder and `.zip` archives removed from `main`.
- [x] Merged as #9 (2026-12-11).

**PR B (new branch from `main`), after PR 2 of `exp/vggt_non_rigid`:**

- [ ] Rerun the 5 baselines and CoTracker3 on the window file and on each subset. Check that the 5 tuning sequences are not in them.
- [ ] Open a PR into `main`.

### `feat/2d-models` (Q3, Q5, Q6): Alexis, once his window-size study is done

- [ ] D4RT in 2D ([2d_models_spec.md](2d_models_spec.md)).
- [ ] After PR 2 of `exp/vggt_non_rigid`: the Q6 table, with every 2D row (5 baselines, CoTracker3, VGGT, D4RT) scored on the same windows by `scripts/evaluate.py`. Keep the full-video scores as a reference table, since that is the standard DAVIS protocol. VGGT cannot appear in that one.
- [ ] Write up Q5 and Q6.

### `feat/extension` (Q11–Q14): team

Not started. The idea still has to be chosen.

## Rules that apply to every branch

- **Only one `scripts/evaluate.py`: the one from `main`.** A new tracker means one line in `TRACKERS`. A new evaluation option means a generic argument that every tracker can use, never a tracker-specific `if/else`.
- **One protocol per table.** All the rows of a table are scored on the same sequences, windows and queries.
- **Every number in a table comes from `scripts/evaluate.py`.** CSVs go in `results/` and are added with `git add -f`.
- After any change to a loader or to the metrics, check that the `gt` tracker still gives 1.0 everywhere.
