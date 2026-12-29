# Project summary: 2D/3D point tracking with VGGT and D4RT

> **Temporary document.** This summary and the full guide (`PROJECT_GUIDE.md`) are temporary. They only exist to help us understand where the project stands and what we have done so far. They are not a deliverable and will be replaced by the report.

> **Updated on 2026-12-29.** The text below describes the state of 2026-12-16. The passages that contradicted later decisions have been corrected, but the statuses (IN PROGRESS, NOT DONE YET) were not all revised. Since then:
> - **Step 1 for VGGT, Step 2 and Step 4 are finished and merged** ([vggt_step1_findings.md](vggt_step1_findings.md), [step2_analysis.md](../results/step2_analysis.md), [extension_analysis.md](../results/extension_analysis.md)).
> - **Step 3 is finished and merged** (#16): see [step3_analysis.md](../results/step3_analysis.md).
> - The decisions in force and the remaining work are in [next_steps.md](next_steps.md).

*State as of 2026-12-16. Short version of `PROJECT_GUIDE.md`, which follows the same outline and has all the details.*

**Statuses**: **DONE**, **IN PROGRESS** or **NOT DONE YET**. Scores go from 0 to 1, and higher is better (except EPE).

---

## 0. Abbreviations and vocabulary

| Abbreviation | Meaning |
|---|---|
| TAP | Tracking Any Point: track any point of a video |
| VGGT | Visual Geometry Grounded Transformer (Meta) |
| D4RT | Dynamic 4D Reconstruction and Tracking (DeepMind); Open-D4RT = its public re-implementation |
| DAVIS | Densely Annotated VIdeo Segmentation: the 30 videos of the 2D benchmark |
| ADT, PStudio | Aria Digital Twin, Panoptic Studio: TAPVid-3D sources (with DriveTrack) |
| AJ, 3D-AJ | Average Jaccard: main metric (position + visibility) |
| APD (<δ_avg) | Average Percentage of points within Delta: position accuracy |
| OA | Occlusion Accuracy: correctness of the predicted visibility |
| EPE | End-Point Error: mean distance to the ground truth (lower is better) |
| TP / FP / FN | True positive / false positive / false negative |
| GT | Ground Truth |
| LK | Lucas-Kanade (classical optical flow) |
| DINOv3 | self-DIstillation with NO labels v3: self-supervised image features |
| ViT | Vision Transformer |
| DPT | Dense Prediction Transformer (dense-map head) |
| DA3 | Depth Anything 3 (depth estimator) |
| LoRA | Low-Rank Adaptation: fine-tuning with small matrices |
| AMP | Automatic Mixed Precision: fp16/fp32 computation |
| fp16, fp32 | 16- / 32-bit floating point |
| Q, K, V | Query, Key, Value: attention projections |
| BCE, L1 | Binary Cross-Entropy, absolute-value loss |
| RSD | Relative Standard Deviation: standard deviation / mean |
| GPU, RAM | Graphics card, system memory |
| PR, TA | Pull Request, Teaching Assistant |

Vocabulary: **benchmark** = standard evaluation set; **baseline** = simple reference method; **query** = point $(t, x, y)$ to track; **token / patch** = vector / image square processed by a transformer; **checkpoint** = weights file; **cache** = result computed once and stored; **fine-tuning** = training an existing model further; **gate** = measurement that decides whether a plan goes ahead; **upper bound** = best achievable score if one part were perfect.

---

## 1. The assignment

### 1.1 Context
Project 3 of the AML 2026 course (Politecnico di Torino, TA Alessandro Marinai). We study two large models, VGGT and D4RT, on point tracking in 2D (TAP-Vid DAVIS) and 3D (TAPVid-3D).

### 1.2 The four steps
1. **Find a flaw** of each model and a subset that shows it (Q1, Q2).
2. **2D tracking**: VGGT, D4RT and 6 baselines (LK, 3 DINOv3 variants, LK + DINOv3, CoTracker3) (Q3–Q6).
3. **3D tracking**: adapt VGGT to 3D, compare with D4RT and 5 "2D tracker + depth" baselines (Q7–Q10).
4. **Lightweight extension with training** (LoRA, AMP, caching), approved by the TA (Q11–Q14).

### 1.3 Deliverables
Code, report (Q1–Q14), oral exam on the 4 papers and on every library method used.

---

## 2. The task: point tracking
Given a video and queries $(t, x, y)$, the model returns the point's position in every frame (2D, or 3D) and whether it is visible. Difficulties: occlusions, drift, deformations, and in 3D unknown depth and camera motion. In 3D, TAPVid-3D expects coordinates in the **camera frame of each frame**.

---

## 3. The benchmarks

### 3.1 TAP-Vid DAVIS (2D)
30 real, hand-annotated videos. **Query-first** protocol: each point is queried at its first visible frame. **Decision**: 5 videos reserved for hyper-parameter tuning (`davis_tuning`), the other 25 for evaluation (`davis_no_tuning`), so that we never tune on test data.

### 3.2 TAPVid-3D (3D)
4,569 real clips with measured 3D (ADT, DriveTrack, PStudio). **Decision**: official queries, to be comparable with the paper. Main subset: Apartment (ADT) and juggle_5 (PStudio).

### 3.3 WorldTrack
TAPVid-3D in a world frame. Only used in the first D4RT analysis, then dropped because it is not comparable with the D4RT paper.

---

## 4. The metrics

### 4.1 In 2D
On an image brought to 256×256, with thresholds from 1 to 16 pixels:
- **OA**: share of frames where the predicted visibility is right. Careful: always saying "visible" already gives about 0.73 on DAVIS.
- **APD**: share of visible points predicted close enough.
- **AJ**: $TP / (TP + FP + FN)$. Penalises both position and visibility errors. This is the main metric.

### 4.2 In 3D
Same metrics, with two differences:
- the threshold grows with the point's depth;
- the prediction is first rescaled by **one median factor** per sequence, because a single camera does not know absolute scale. A scale that drifts over time is therefore not corrected.

Thresholds are very strict, hence low 3D scores everywhere (a few %).

### 4.3 WorldTrack
Global APD and EPE, with other thresholds: not comparable with the official metrics.

### 4.4 Our diagnostics
- **Jitter**: how much a trajectory shakes.
- **Scale stability** (RSD): how much the depth scale varies over time.
- Spearman **correlations**.

---

## 5. The models

### 5.1 VGGT
Meta's transformer that predicts cameras, depth, 3D points and 2D tracks from several images in one pass. Very good at **static** geometry. **Limits**: the paper says it fails on large non-rigid deformations. Its good published tracking scores come from a fine-tuned model that is **not released**, so the public VGGT is weak at 2D tracking.

### 5.2 D4RT
DeepMind's model for **dynamic** scenes. An encoder summarises the video, then a decoder answers queries "where is this point at this time, in this frame". With this mechanism it gives depth, 3D tracks and cameras.
- **Suspected limit**: each query is decoded independently, with no link between neighbouring frames.
- **Open-D4RT** (what we use): 32-frame clips. 2D is only a secondary objective (weight 0.1 vs 1.0 for 3D).

### 5.3 Why both
They are opposites: one is static and tracks in 2D, the other is dynamic and natively 3D. Comparing them shows what each design brings.

---

## 6. Our strategy

### 6.1 One shared evaluation framework
Same loaders, same tracker interfaces and official metric code. Every number comes from `scripts/evaluate.py`. **Why**: otherwise the rows of a table are not comparable.

### 6.2 Tuning separated from evaluation
Hyper-parameters are chosen on 5 videos that are never used for evaluation.

### 6.3 Isolating errors
**Upper bounds** separate error causes: lifting the true 2D tracks with the estimated depth isolates the depth error. Likewise, jitter is compared with the ground truth before blaming a model.

### 6.4 Caches
Heavy computations (DINOv3 features, depth, D4RT encoder output) are done once and stored.

### 6.5 Organisation
One branch per spec, merged into `main` through PRs.
- **Maxime**: 2D baselines, extension.
- **Mohammadreza**: shared framework, depth, Step 1 for D4RT, 3D baselines.
- **Paul**: VGGT 2D and Step 1 for VGGT.
- **Alexis**: D4RT 2D tracker.

### 6.6 Key decisions
- **2026-11-25**: one branch per spec; for D4RT, compare with the ground truth first.
- **2026-11-26**: tuning videos separated from evaluation.
- **2026-12-07**: official queries for TAPVid-3D; PR order fixed.
- **2026-12-10/11**: next-steps plan; generic "2D tracker + depth" wrapper for the 3D baselines.
- **2026-12-16**: while waiting for Paul, Maxime takes the extension and Mohammadreza the 3D baselines (no dependency on Paul).
- **2026-12-16**: extension = LoRA on the D4RT decoder for 2D, after a positive gate. Data = Kubric (CoTracker3 release).
- **2026-12-22**: 3D rows lift with the dataset intrinsics; VGGT's predicted intrinsics are an ablation.
- **2026-12-26**: Q6 is scored on full videos with first-visible queries (25 videos); no evaluation on windows.
- **2026-12-27**: the repo is cleaned up after Step 3 and before the report.

---

## 7. Step 1: a flaw of each model

### 7.1 D4RT: jittery 3D trajectories — **DONE**
- **Hypothesis**: independent decoding of queries makes trajectories unstable.
- **Results**: on 3 DriveTrack clips and 1 PStudio clip, predicted trajectories jitter much more than the ground truth (about 16 to 70 times on DriveTrack, 6.9 times on PStudio). Scores are low: 3D-AJ 2.6% on DriveTrack, vs 25.7% in the paper.
- **Conclusion**: the jitter is established; its cause is not proven. The gap with the paper remains unexplained (no bug found). Limited evidence: 4 sequences.

### 7.2 VGGT: non-rigid motion — **IN PROGRESS** (Paul)
- **Principle**: compare VGGT with CoTracker3 on 20-frame windows, on rigid and non-rigid videos.
- **Current results**: AJ 0.30 for VGGT vs 0.75 for CoTracker3.
- **Our check**: VGGT's failures are weakly linked to non-rigidity and more to motion amplitude. The paper's claim is therefore only weakly supported by our data.

---

## 8. Step 2: 2D tracking

### 8.1 VGGT and D4RT in 2D (Q3)
- **VGGT** — **IN PROGRESS**: public tracking head on 20-frame windows.
- **D4RT** — **IN PROGRESS**: we read the decoder's native 2D output. On the 5 tuning videos: AJ 0.380 (below LK) but OA 0.942, the best of all. This OA advantage does not hold on the 25 evaluation videos (AJ 0.309, OA 0.766). fp16 does not change the score and runs 3 times faster.

### 8.2 The baselines (Q4) — **DONE**
- **LK**: tracks each point frame to frame assuming constant brightness. An image pyramid handles large motions, and a forward-backward test decides visibility. Very precise, but drifts.
- **DINOv3 similarity**: in each frame, looks for the patch most similar to the starting point. No drift, but coarse (16 px patches) and can jump to a similar object.
- **DINOv3 prototype**: same, but the reference appearance is slowly updated.
- **LK + DINOv3**: LK, checked by DINOv3, which re-localises the point when LK goes wrong.
- **DINOv3 + constant velocity**: local search around the position predicted from the last displacement.
- **CoTracker3**: learned tracker, used as is.

### 8.3 Tuning
Grid search on the 5 tuning videos, ranked by AJ.

### 8.4 Results (Q6) — **DONE**
On the 25 evaluation videos:

| Tracker | AJ | APD | OA |
|---|---:|---:|---:|
| CoTracker3 | 0.607 | 0.755 | 0.873 |
| LK + DINOv3 | 0.411 | 0.537 | 0.763 |
| LK | 0.351 | 0.523 | 0.746 |
| DINOv3 similarity | 0.312 | 0.453 | 0.763 |
| DINOv3 prototype | 0.309 | 0.449 | 0.767 |
| DINOv3 + constant velocity | 0.291 | 0.433 | 0.799 |
| D4RT | 0.309 | 0.473 | 0.766 |
| VGGT | 0.247 | 0.356 | 0.607 |
| Static (floor) | 0.077 | 0.155 | 0.729 |

**Key takeaways**:
- the learned tracker dominates;
- combining LK (precise) and DINOv3 (robust) gives the best baseline;
- sub-pixel precision matters more than coarse robustness;
- the prototype brings nothing;
- predicting visibility remains hard without learning.

Full comments: [step2_analysis.md](../results/step2_analysis.md).

### 8.5 Shared figure (Q5) — **NOT DONE YET**

---

## 9. Step 3: 3D tracking

### 9.1 The problem
Going from 2D to 3D needs a depth, the camera parameters, and the camera poses as soon as a common frame is needed.

### 9.2 Depth estimation — **DONE**
VGGT and Depth Anything 3 give depth, intrinsics and poses. Long videos are processed in 8-frame windows, stitched by aligning scale and frame on the shared frames.

### 9.3 Lifting 2D tracks to 3D — **DONE**
We read the depth under each point and back-project with the camera model. During an occlusion, the last valid depth is kept. Tested exact: 1.0 everywhere with the true depth.

### 9.4 VGGT in 3D (Q7) — **DONE**
- **Upper bound** (perfect 2D tracks + estimated depth): 3D-AJ 0.169 with VGGT, vs 0.086 with Depth Anything 3. VGGT also has a more stable scale over time. **Decision**: VGGT depth for the 3D baselines.
- Even with perfect tracking, depth strongly limits the score.
- End-to-end VGGT 3D, with the dataset intrinsics: 0.053 on average.

### 9.5 The 5 3D baselines (Q8) — **DONE** (Mohammadreza)
Each 2D tracker runs both ways, then its tracks are lifted with VGGT depth and the dataset intrinsics. The constant-velocity variant reasons in 3D in the world frame, hence the need for poses.

Old scores, obtained with VGGT's predicted intrinsics and replaced by the Q10 table of section 9.7 (do not quote):

| Tracker | Mean 3D-AJ |
|---|---:|
| CoTracker3 + depth | 0.051 |
| LK + DINOv3 + depth | 0.031 |
| DINOv3 + depth | 0.027 |
| DINOv3 + depth + constant velocity | 0.027 |
| LK + depth | 0.020 |

Same ranking as in 2D. On juggle_5, everything is around 0.02, far from the 0.185 bound: this comes from VGGT's predicted focal length (found on 2026-12-21). With the dataset intrinsics, CoTracker3 + depth reaches 0.160.

### 9.6 D4RT on this subset — **DONE**
Native 3D output, without the dataset intrinsics: 0.063 on average. With the dataset intrinsics, like the baselines: 0.103.

### 9.7 Full figure and table (Q9, Q10) — **DONE**

| Tracker | Mean 3D-AJ |
|---|---:|
| CoTracker3 + depth | 0.142 |
| D4RT, dataset intrinsics | 0.103 |
| LK + DINOv3 + depth | 0.096 |
| DINOv3 + depth, with or without constant velocity | 0.077 |
| LK + depth | 0.077 |
| D4RT, native 3D (no dataset intrinsics) | 0.063 |
| VGGT 3D | 0.053 |

Details in [step3_analysis.md](../results/step3_analysis.md).

---

## 10. Step 4: the extension

### 10.1 The choice — **DONE**
**Improve D4RT for 2D tracking.**
- **Why**: D4RT sees visibility very well but localises poorly. 2D is secondary in its training. Its architecture lets us freeze the encoder, cache its output, and train only a little of the decoder, as the assignment requires.
- **Question**: is the limit in how the decoder reads the scene (fixable), or in what the encoder stored (not fixable without retraining it)?
- **Planned experiments**: heads only, LoRA rank 8, LoRA rank 16.
- **Discarded alternative**: VGGT's tracking head, because its cache would be 100 times heavier and it depends on Paul's work.
- Email sent to the TA, answer pending.

### 10.2 Kubric data — **IN PROGRESS** (download)
Synthetic videos with perfect tracks, from the CoTracker3 release, cut into 32-frame clips at 256×256. Evaluation data is never used for training.

### 10.3 Loading Open-D4RT without crashing — **DONE**
The 14 GB checkpoint crashed the laptop. Fix: keep only the weights and load them on demand without copies (mmap, `meta` device), then compute in fp16.

### 10.4 Encoder cache — **DONE**
The encoder is frozen: its output is computed once per clip (10.5 MB). Checked identical to the full computation.

### 10.5 LoRA — **DONE**
- **Principle**: instead of changing a large weight matrix, we add to it the product of two small trainable matrices, zero at the start. The model therefore starts identical to the original.
- **Our setup**: 1.4 M (rank 8) or 2.8 M (rank 16) trainable parameters, on the decoder's attention and MLP layers. It is plugged in as a weight parametrization, because PyTorch's attention reads its weights directly. 4 tests pass.

### 10.6 AMP
Half precision where it is safe. Validated for inference; to be used for training.

### 10.7 to 10.10 Training, `d4rt_lora` trackers, evaluations, write-up — **NOT DONE YET**

---

## 11. Problems met
- Memory saturated by the D4RT checkpoint: fixed (section 10.3).
- On Windows, GPU memory spills into RAM instead of failing, which gives slow runs and then crashes.
- CoTracker3 on full videos does not fit on the laptop: run it on Colab.
- Kubric's "visibility" field is actually an occlusion flag.
- Interrupted downloads: the script now retries automatically.

**Lesson**: always check the framework with the `gt` tracker and compare with the ground truth before concluding.

---

## 12. Open points
- The Open-D4RT / paper gap in 3D is not explained.
- VGGT uses two different 2D trackers, one for Q6 and one for Q10. Proposal: state it in the report.
- The TA's answer on the extension is pending.

---

## 13. Where to find what
- **Assignment**: `steps.md`.
- **Papers**: `Papers/`.
- **Work plan**: `docs/`.
- **Code**: `src/` and `scripts/` (evaluation always goes through `scripts/evaluate.py`).
- **Results**: `results/2d/`, `results/3d/` and the analyses in `results/*.md`.
- **All the details**: `PROJECT_GUIDE.md`.
