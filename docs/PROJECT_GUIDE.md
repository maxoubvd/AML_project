# Project guide: 2D/3D point tracking with VGGT and D4RT

> **Temporary document.** This guide and its short version (`PROJECT_GUIDE_SUMMARY.md`) are temporary. They only exist to help us understand where the project stands and what we have done so far. They are not a deliverable and will be replaced by the report.

> **Updated on 2026-12-29.** The text below describes the state of 2026-12-16. The passages that contradicted later decisions have been corrected, but the statuses (IN PROGRESS, NOT DONE YET) were not all revised. Since then:
> - **Step 1 for VGGT, Step 2 and Step 4 are finished and merged** ([vggt_step1_findings.md](vggt_step1_findings.md), [step2_analysis.md](../results/step2_analysis.md), [extension_analysis.md](../results/extension_analysis.md)).
> - **Step 3 is finished and merged** (#16): see [step3_analysis.md](../results/step3_analysis.md).
> - The decisions in force and the remaining work are in [next_steps.md](next_steps.md).

*State as of 2026-12-16.*

This guide explains the whole project: the assignment, the models, the benchmarks, the metrics, our strategy, every step with its algorithms, and all the results obtained so far. It is meant as a reference while writing the report and preparing the oral exam.

**How to read it**

- Every part has a status: **DONE** (merged into `main` or validated), **IN PROGRESS** (work on an unmerged branch, or partly done) or **NOT DONE YET**.
- We always separate what **a paper states** from what **we infer**. Inferences are marked "*Our interpretation*".
- The strength of the evidence is given ("preliminary, 2 sequences", etc.). Many of our results rest on few sequences.
- Scores are between 0 and 1 (0.380 = 38.0%). For all tracking metrics (AJ, APD, OA, defined in section 4), higher is better. For EPE, lower is better.
- All abbreviations are defined in [section 0](#0-abbreviations-and-vocabulary), and the main ones also at their first use.

---

## Contents

0. [Abbreviations and vocabulary](#0-abbreviations-and-vocabulary)
1. [The assignment](#1-the-assignment)
2. [The task: point tracking (TAP)](#2-the-task-point-tracking-tap)
3. [The benchmarks](#3-the-benchmarks)
4. [The metrics, with their formulas](#4-the-metrics-with-their-formulas)
5. [The models: VGGT and D4RT](#5-the-models-vggt-and-d4rt)
6. [Our overall strategy](#6-our-overall-strategy)
7. [Step 1: a subset that exposes a flaw (Q1, Q2)](#7-step-1-a-subset-that-exposes-a-flaw-q1-q2)
8. [Step 2: 2D tracking (Q3 to Q6)](#8-step-2-2d-tracking-q3-to-q6)
9. [Step 3: 3D tracking (Q7 to Q10)](#9-step-3-3d-tracking-q7-to-q10)
10. [Step 4: the extension (Q11 to Q14)](#10-step-4-the-extension-q11-to-q14)
11. [Technical problems and lessons](#11-technical-problems-and-lessons)
12. [Open points](#12-open-points)
13. [Appendix: where to find what](#13-appendix-where-to-find-what)

---

## 0. Abbreviations and vocabulary

### 0.1 Abbreviations

**Metrics and statistics**

| Abbreviation | Meaning | In short |
|---|---|---|
| AJ | Average Jaccard | Main tracking metric: combines position and visibility (section 4.1) |
| 3D-AJ | Average Jaccard in 3D | Same with a 3D threshold (section 4.2) |
| APD, APD_3D | Average Percentage of points within Delta | Share of visible points predicted close enough, also written <δ_avg |
| <δ_avg | Mean of the <δ^x | Name of APD in the TAP-Vid paper; <δ^x = share of points within x pixels |
| OA | Occlusion Accuracy | Share of frames where the predicted visibility is correct |
| EPE | End-Point Error | Mean distance between predicted and true position (lower is better) |
| TP, FP, FN | True Positive, False Positive, False Negative | Used to compute AJ |
| RSD | Relative Standard Deviation | Standard deviation / mean |
| GT | Ground Truth | Benchmark annotations; the `gt` tracker returns them |
| $\rho$, p | Spearman's rho, p-value | Rank correlation and its significance |

**Benchmarks and datasets**

| Abbreviation | Meaning | In short |
|---|---|---|
| TAP | Tracking Any Point | The task: track any point of a video |
| TAP-Vid | Tracking Any Point in Video | 2D benchmark by DeepMind (NeurIPS 2022) |
| TAPVid-3D | TAP-Vid in 3D | 3D benchmark (NeurIPS 2024) |
| DAVIS | Densely Annotated VIdeo Segmentation | The 30 real videos used by TAP-Vid |
| ADT | Aria Digital Twin | TAPVid-3D source: indoor scenes recorded with Aria glasses |
| PStudio | Panoptic Studio | TAPVid-3D source: multi-camera dome at Carnegie Mellon University |
| DriveTrack | — | TAPVid-3D source built from Waymo (autonomous driving) |
| WorldTrack | — | St4RTrack's benchmark, in a world frame |
| MOVi-F | Multi-Object Video, variant F | Synthetic dataset generated with Kubric |
| Co3D | Common Objects in 3D | 3D object dataset (used to train VGGT and D4RT) |
| MVS (BlendedMVS, MVS-Synth) | Multi-View Stereo | Multi-view reconstruction datasets |
| TartanAir, ScanNet, MegaDepth | — | Other 3D datasets (proper names) |

**Models and methods**

| Abbreviation | Meaning | In short |
|---|---|---|
| VGGT | Visual Geometry Grounded Transformer | Meta's multi-view geometry model (section 5.1) |
| D4RT | Dynamic 4D Reconstruction and Tracking | DeepMind's 4D model (section 5.2) |
| LK | Lucas-Kanade | Classical optical-flow method (section 8.2.1) |
| DINO, DINOv3 | self-DIstillation with NO labels, version 3 | Meta's self-supervised model that provides image features |
| ViT, ViT-g, ViT-S | Vision Transformer, giant and small sizes | Transformer that treats an image as a sequence of patches |
| DPT | Dense Prediction Transformer | Head that outputs dense maps (depth, points) |
| DA3-SMALL | Depth Anything 3, small version | Depth and camera estimator |
| TAP-Net | Tracking Any Point network | Reference tracker released with TAP-Vid (DeepMind) |
| TAPIR | Tracking Any Point with per-frame Initialization and temporal Refinement | DeepMind tracker with iterative refinement |
| CoTracker2, CoTracker3 | — | Meta's learned trackers (CoTracker3 is a baseline) |
| St4RTrack | — | 4D tracking method that defined WorldTrack |
| LoRA | Low-Rank Adaptation | Fine-tuning with low-rank matrices (section 10.5) |
| AMP | Automatic Mixed Precision | Computing in mixed fp16/fp32 precision (section 10.6) |
| CLS | Classification token | Global token added by a ViT, dropped for DINOv3 |
| MLP | Multi-Layer Perceptron | Small network of linear layers (feed-forward block) |
| Q, K, V | Query, Key, Value | The three projections of attention |
| BCE | Binary Cross-Entropy | Loss for a binary output (visibility) |
| L1 | L1 norm | Loss = absolute value of the error |
| L2 (normalisation) | Euclidean norm | L2-normalising = dividing a vector by its length |
| $A$, $B$, $r$, $\alpha$ | LoRA factors, rank and scale | $W' = W + \frac{\alpha}{r}BA$ |

**Hardware, formats and tools**

| Abbreviation | Meaning | In short |
|---|---|---|
| GPU, CPU, TPU | Graphics / Central / Tensor Processing Unit | Graphics card, processor, Google's accelerator |
| RAM | Random Access Memory | System memory |
| RTX 4060, RTX 3050, T4 | NVIDIA GPU models | Laptop GPU (8 GB), another team PC (6 GB), Colab's free GPU |
| fp16, fp32 | Floating point, 16 / 32 bits | Half and single precision |
| mmap | Memory mapping | Mapping a file to virtual memory, loaded on demand |
| NaN | Not a Number | "Undefined" floating-point value |
| LiDAR | Light Detection And Ranging | Laser sensor that measures distances |
| RGB | Red, Green, Blue | Colour image |
| PNG, JPEG, CSV, PDF | File formats | Lossless image, compressed image, text table, document |
| MB, GB | Megabyte, gigabyte | Memory size units |
| px | Pixel | — |
| PR | Pull Request | Request to merge a branch into `main` on GitHub |
| TA | Teaching Assistant | Supervises the project |
| AML | Advanced Machine Learning | The course |
| CVPR, NeurIPS | Conferences | Computer vision and machine learning conferences |
| Q1–Q14 | Assignment questions | See section 1.2 |

**Abbreviations in tables**

| Abbreviation | Meaning |
|---|---|
| vis. | visibility (visibility threshold) |
| sim. | similarity (similarity threshold) |
| FB | forward-backward (LK consistency threshold) |
| upd. | update (prototype update threshold) |
| τ | soft-argmax temperature |

### 0.2 Vocabulary

| Term | Meaning |
|---|---|
| benchmark | Standard evaluation dataset, with its protocol and metrics |
| baseline | Simpler reference method the models are compared with |
| tracker | Method that tracks points |
| query | The point $(t, x, y)$ to track |
| frame | One image of a video |
| patch | Small image square (16×16 or 14×14 pixels) treated as one element by a ViT |
| token | Vector representing one element (patch, camera, query) in a transformer |
| tubelet | Spatio-temporal patch (several frames × one pixel square) |
| embedding | Learned vector encoding a piece of information (a time, a position) |
| features | Descriptive vectors produced by a network |
| encoder / decoder | Part that summarises the input / part that extracts answers from it |
| self-attention / cross-attention | Tokens attend to each other / tokens query other tokens |
| backbone | Large feature network on which heads are plugged |
| head | Small final module producing one specific output |
| feed-forward | In a single pass, without iterative optimisation |
| checkpoint | File containing the weights of a trained model |
| fine-tuning | Training an already trained model further on a new task or new data |
| cache | Results computed once and stored on disk for reuse |
| wrapper | Class wrapping an existing model to give it our interface |
| pipeline | Full processing chain, from data to score |
| gate | Preliminary measurement that decides whether a plan goes ahead |
| sanity check | Quick consistency test |
| hash | Short unique fingerprint of some content, used as a cache file name |
| query-first / strided | TAP-Vid query protocols (section 3.1) |
| anchor clips | Open-D4RT's method for videos longer than 32 frames (section 5.2) |
| soft-argmax | Position averaged with softmax weights, for sub-patch precision |
| pinhole | Simple perspective camera model |
| coarse to fine | From coarse to fine (image pyramid) |
| forward-backward | Round-trip consistency test of a track |
| underflow | Number too small to be represented, rounded to zero |
| upper bound | Best possible score if one part of the pipeline were perfect |

---

## 1. The assignment

### 1.1 Context

This is project 3 of the Advanced Machine Learning (AML) 2026 course (Politecnico di Torino), supervised by the TA (Teaching Assistant) Alessandro Marinai. The topic is **point tracking** in 2D and 3D with two large recent models:

- **VGGT** (Visual Geometry Grounded Transformer, Meta, CVPR 2025): a multi-view 3D reconstruction model that also has a 2D tracking head.
- **D4RT** (Dynamic 4D Reconstruction and Tracking, Google DeepMind, 2025): a 4D (3D + time) reconstruction model for dynamic scenes that tracks points natively in 3D. The official code is not released, so we use the community re-implementation **Open-D4RT**.

Two benchmarks are used to evaluate them: **TAP-Vid DAVIS** (2D) and **TAPVid-3D** (3D). TAP stands for Tracking Any Point and DAVIS for Densely Annotated VIdeo Segmentation.

The assignment is in `steps.md` and `project_3_Tracking_AML2026.pdf`.

### 1.2 The four steps and the 14 questions

| Step | What is asked | Questions |
|---|---|---|
| **1. Subset selection** | Read the papers, look at both models' predictions, find a **flaw**, and pick a subset of the benchmarks that exposes it. | **Q1**: which flaw, and why, according to the papers, does the model fail? **Q2**: at least 3 commented qualitative examples, quantified with the benchmark metrics. |
| **2. 2D tracking** | Evaluate VGGT, D4RT and 6 mandatory baselines on the TAP-Vid subset: pyramidal Lucas-Kanade (LK), DINOv3 similarity, DINOv3 prototype, LK + DINOv3, DINOv3 + constant velocity, CoTracker3. | **Q3**: how to get 2D tracks from VGGT and D4RT? **Q4**: how is each baseline implemented? **Q5**: predictions of every method on the same example. **Q6**: table of AJ (Average Jaccard), <δ_avg (position accuracy, written APD in our tables), OA (Occlusion Accuracy) (Tab. 3 of TAP-Vid). |
| **3. 3D tracking** | D4RT is natively 3D. VGGT has to be adapted (its own depth or Depth Anything). 5 mandatory baselines of the form "2D tracker + depth": LK + depth, DINOv3 + depth, DINOv3 + depth + constant velocity, LK + DINOv3 + depth, CoTracker3 + depth. They need **camera poses** to share a common reference frame. | **Q7**: how to adapt VGGT to 3D? **Q8**: implementation of the baselines. **Q9**: predictions on the same example. **Q10**: table of 3D-AJ, APD (Average Percentage of points within Delta), OA (Tab. 3 of TAPVid-3D). |
| **4. Extension** | An extension **with training** (fine-tune at least one component of one model) that addresses a measured limitation. It must run on Colab: small subset of parameters, **LoRA** (Low-Rank Adaptation), **AMP** (Automatic Mixed Precision), **feature caching**. To be discussed with the TA first. Three possible directions: (1) improve VGGT in 3D, (2) improve D4RT in 2D, (3) own idea on our baselines. | **Q11**: which problem? **Q12**: which implementation? **Q13**: new rows in the task's table, same protocol. **Q14**: comment on the results. |

### 1.3 Deliverables and oral exam

- PyTorch **code** for all steps, with the scripts or notebooks that reproduce the results.
- A **report** answering Q1–Q14.
- **Oral exam**: technical questions on the four papers (VGGT, D4RT, TAP-Vid, TAPVid-3D) and on **any library method we use** (we must be able to explain how it works: OpenCV's Lucas-Kanade, DINOv3, CoTracker3, Depth Anything, etc.).

---

## 2. The task: point tracking (TAP)

**Tracking Any Point (TAP)**: given a video and a list of **queries**, where a query is a point $(t_q, x_q, y_q)$ ("pixel $(x_q, y_q)$ in frame $t_q$"), the model must return for each query:

- **in 2D**: the position $(x_t, y_t)$ of the same physical point in every frame $t$;
- **in 3D**: the position $(X_t, Y_t, Z_t)$ of that point in space, usually in the camera frame of frame $t$;
- in both cases, a **visibility** flag per frame (the point can be hidden by another object, or leave the image).

In the code, a query is stored as $(t, x, y)$ in pixels. A 2D tracker returns `tracks` of shape $(T, N, 2)$ and `visible` of shape $(T, N)$. A 3D tracker returns `tracks` of shape $(T, N, 3)$.

**Why it is hard:**

- **Occlusions**: the model must know a point is hidden, then find it again when it reappears.
- **Drift**: chaining small frame-to-frame displacements accumulates errors.
- **Appearance changes**: rotation, lighting, deformation (a dancer changes shape: **non-rigid** motion).
- **In 3D**, in addition: **depth** is not observed directly with a single camera (scale ambiguity), and the camera itself moves (camera motion must be separated from object motion).

**3D reference frames.** Two conventions come up all the time:

- **Per-frame camera frame**: at each frame $t$, coordinates are expressed in the camera frame at time $t$ ($Z$ axis = depth in front of the camera). This is the TAPVid-3D convention.
- **World frame**: a fixed frame (often the camera of frame 0). A static point keeps the same world coordinates even if the camera moves. One goes from one to the other with the camera **pose** (`cam_to_world` matrix, rotation $R$ and translation $\mathbf{t}$): $P_\text{world} = R\,P_\text{cam} + \mathbf{t}$.

---

## 3. The benchmarks

### 3.1 TAP-Vid DAVIS (2D)

**What it is.** TAP-Vid (Doersch et al., NeurIPS 2022) is a family of point-tracking benchmarks. Its **DAVIS** subset takes the **30 real validation videos** of DAVIS 2017 (video segmentation): animals, sport, dance, vehicles. Videos are about 480×854 pixels and a few dozen to about a hundred frames long. Human annotators clicked points and tracked them (helped by optical flow), marking the frames where each point is occluded.

**Why DAVIS.** Real videos, varied motion, lots of non-rigidity and occlusion. It is the standard 2D benchmark on which recent trackers report results (CoTracker, TAPIR…), and it is small (30 videos), so it can be evaluated on a laptop.

**What our loader reads** (`src/datasets/tapvid.py`): the official pickle `data/tapvid_davis/tapvid_davis/tapvid_davis.pkl`. For each video it yields a dictionary: `name`, `video` $(T,H,W,3)$, `queries` $(N,3)$ as $(t,x,y)$ pixels, `gt_tracks` $(T,N,2)$, `gt_visible` $(T,N)$. It converts the coordinates (normalised to [0, 1] in the pickle) to pixels, drops tracks that are never visible, and can load only a list of sequences (subset file in `configs/subsets/`).

**"Query-first" protocol.** TAP-Vid defines two ways of picking queries:

- **first**: each track is queried at its **first visible frame**. The tracker only has to predict forward. This is our DAVIS protocol.
- **strided**: each track is queried every 5 frames where it is visible, and the tracker must also predict backward.

**Our DAVIS subsets:**

| File | Content | Use |
|---|---|---|
| `davis_tuning.txt` | camel, cows, horsejump-high, bike-packing, india | Tuning of baseline hyper-parameters. **Must never appear in an evaluation subset.** |
| `davis_no_tuning.txt` | the other 25 videos | Main 2D evaluation |
| `davis_test.txt` | goat, breakdance | Quick sanity check |

### 3.2 TAPVid-3D (3D)

**What it is.** TAPVid-3D (Koppula et al., NeurIPS 2024) extends TAP to 3D. It gathers **4,569 clips** from three real sources where 3D is known from sensors:

| Source | Content | Clips | Characteristics |
|---|---|---|---|
| **ADT** (Aria Digital Twin) | Indoor scenes recorded with Aria glasses, digital twin of the room | 1,956 | 512×512, 300 frames, up to 1,024 tracks, moving camera |
| **DriveTrack** (Waymo) | Urban driving, tracks on vehicles, depth from LiDAR | 2,457 | 1920×1280, 25 to 300 frames |
| **Panoptic Studio** (PStudio) | People in a multi-camera dome (juggling, basketball…) | 156 | 640×360, 150 frames, fixed camera |

Each `.npz` file contains: JPEG images, 3D tracks `tracks_XYZ` in the **per-frame camera frame**, visibility, intrinsics `fx_fy_cx_cy`, and the official queries `queries_xyt`.

**What our loader reads** (`src/datasets/tapvid3d.py`): the `.npz` files of a folder (e.g. `data/tapvid3d/`). It decodes the images and yields the same dictionary as in 2D, with `gt_tracks` $(T,N,3)$ and `intrinsics` $(f_x, f_y, c_x, c_y)$. **Team decision (2026-12-07)**: we use the official `queries_xyt`, so that we are scored on the same queries as the paper. If they are missing (some WorldTrack files), we fall back to query-first with a warning.

**Why TAPVid-3D.** It is the only 3D point-tracking benchmark on real videos with reliable ground truth, and the D4RT paper reports scores on it (Table 4), which lets us check our pipeline.

**Our 3D subsets:**

| File | Content | Use |
|---|---|---|
| `tapvid3d_test.txt` | `Apartment_release_clean_seq148_7` (ADT, 300 frames, 830 queries) and `juggle_5` (PStudio, 150 frames, 461 queries) | Main 3D table (Q7, Q10) |
| `step1_d4rt.txt`, `step1_pstudio.txt` | 3 short DriveTrack clips + `basketball_22` (PStudio) | Step 1 for D4RT |

### 3.3 WorldTrack (used only at the start)

WorldTrack is the benchmark of the St4RTrack paper: TAPVid-3D sequences expressed in a **world frame** (frame 0), with its own metrics (global APD, EPE). The Open-D4RT repository ships an evaluation script for this protocol (`scripts/eval_track3d_in_worldtrack.py` in our repo). We used it for the first D4RT analysis (section 7.1.1), then dropped it for the official TAPVid-3D metrics, because its numbers cannot be compared with those of the D4RT paper.

---

## 4. The metrics, with their formulas

All our metrics come from the **official code** of tapnet (Google DeepMind repository, commit pinned in `requirements-eval.txt`). Our file `src/evaluation/metrics.py` only adapts formats (axis order, $(t,x,y) \to (t,y,x)$ conversion, rescaling). This guarantees that our numbers are comparable with the papers.

### 4.1 2D metrics (TAP-Vid)

**Setup.** Predicted and true coordinates are brought to a **256×256** image ($x$ is multiplied by $256/W$ and $y$ by $256/H$). Thresholds are thus in pixels of a 256×256 image, whatever the original resolution. In *first* mode, only frames **strictly after** the query frame are scored.

Notation, for track $i$ and scored frame $t$:
- $p_{i,t}$ true position, $\hat p_{i,t}$ predicted position;
- $v_{i,t}$ = 1 if the point is truly visible, $\hat v_{i,t}$ = 1 if the model predicts it visible;
- thresholds $\delta \in \{1, 2, 4, 8, 16\}$ pixels.

**OA, Occlusion Accuracy**: share of frames where the predicted visibility is correct.

$$\text{OA} = \frac{1}{|E|}\sum_{(i,t)\in E} \mathbb{1}[\hat v_{i,t} = v_{i,t}]$$

Careful: a model that always says "visible" already gets the share of visible points. On `davis_no_tuning`, the `static` tracker (which does not move and always says visible) has OA = 0.729. OA must be judged against this floor.

**<δ_avg, position accuracy** (written **APD** in our tables): among **truly visible** points, the share predicted within $\delta$ pixels, averaged over the 5 thresholds. It ignores the predicted visibility.

$$<\delta^{x} = \frac{\sum_{(i,t)} v_{i,t}\,\mathbb{1}\big[\|\hat p_{i,t}-p_{i,t}\| < x\big]}{\sum_{(i,t)} v_{i,t}}, \qquad <\delta_\text{avg} = \frac{1}{5}\sum_{x\in\{1,2,4,8,16\}} <\delta^{x}$$

**AJ, Average Jaccard**: the main metric. It combines position and visibility. For a threshold $\delta$:

- **true positive (TP)**: truly visible, predicted visible, and predicted within $\delta$;
- **false positive (FP)**: predicted visible, but truly occluded **or** predicted too far;
- **false negative (FN)**: truly visible, but predicted occluded **or** predicted too far.

$$\text{Jaccard}_\delta = \frac{TP_\delta}{TP_\delta + FP_\delta + FN_\delta}, \qquad \text{AJ} = \frac{1}{5}\sum_{\delta} \text{Jaccard}_\delta$$

A visible point predicted too far counts twice (FP and FN): AJ strongly penalises position errors. Predicting "occluded" when unsure avoids an FP but creates an FN.

**Aggregation.** Metrics are computed per sequence. The `mean` row of our CSV files is the mean over sequences.

### 4.2 3D metrics (TAPVid-3D)

Same ideas, with two important differences.

**1. A depth-dependent threshold.** A 1 cm error is huge for an object at 30 cm and negligible for a car at 30 m. TAPVid-3D therefore turns each pixel threshold $\delta$ into a 3D threshold:

$$\delta_{3D}(i,t) = \delta \cdot \frac{Z_{i,t}}{\sqrt{f_x f_y}}$$

where $Z_{i,t}$ is the **true** depth of the point and $f_x, f_y$ the focal lengths (in pixels, after rescaling the intrinsics so that the short image side is 256). Intuition: $\delta_{3D}$ is the size, at the point's depth, of a $\delta$-pixel error in the image. A point is "correct" if $\|\hat P_{i,t} - P_{i,t}\| < \delta_{3D}$. With $\delta = 1$ this is very strict, which explains why published 3D scores are low (about 3 to 11% 3D-AJ for the baselines of the TAPVid-3D paper, Table 3).

**2. Global median rescaling.** A monocular model does not know the absolute scale (a small nearby room and a large distant room give the same image). Before scoring, the official code multiplies the whole prediction of a sequence by **one** factor:

$$s = \frac{\operatorname{median}\big(\|P_{i,t}\|\big)}{\operatorname{median}\big(\|\hat P_{i,t}\|\big)}, \quad \text{over points visible in both the ground truth and the prediction}$$

where $\|P\|$ is the point's distance to the camera. *Important consequence*: a scale that **drifts over time** (depth correct at the start and 20% too large at the end) cannot be corrected by a single factor. That is why we also measure the temporal stability of the scale (section 4.4).

Then:
- **APD_3D** = share of truly visible points within $\delta_{3D}$, averaged over the 5 thresholds;
- **3D-AJ** = the same Jaccard formula as in 2D, with threshold $\delta_{3D}$;
- **OA** = same as in 2D.

Our wrapper `evaluate_3d` passes the rescaled intrinsics, the queries as $(t, y, x)$ and `scaling="median"`.

### 4.3 WorldTrack metrics (first analysis only)

- **Global APD**: share of points within **fixed** thresholds, after global alignment, in the world frame.
- **EPE** (End-Point Error): mean 3D distance between prediction and ground truth. Lower is better.

These thresholds and this alignment differ from TAPVid-3D: a global APD of 54% and an APD_3D of 6% on the same sequence do not contradict each other.

### 4.4 Diagnostics we added (not official)

- **Jitter**: for each point, the norm of the **second difference** of its 3D position, $\|P_{t+1} - 2P_t + P_{t-1}\|$, averaged. A smooth trajectory has low jitter, even if it moves fast. We compare predicted jitter with ground-truth jitter (Step 1, D4RT).
- **Temporal scale stability (RSD)**: for each frame, the median ratio true depth / estimated depth; then the relative standard deviation (standard deviation / mean) of these medians over the video. 0% = perfectly stable scale.
- **Spearman correlation** ($\rho$): rank correlation between two quantities (e.g. VGGT's AJ and the degree of non-rigidity), with its p-value.

---

## 5. The models: VGGT and D4RT

### 5.1 VGGT (Visual Geometry Grounded Transformer)

**What it does.** VGGT (Wang et al., CVPR 2025) takes a set of images (from 1 to several hundred) of the same scene and predicts, **in a single pass** and in under a second: each camera's parameters (intrinsics and extrinsics), one depth map and one 3D point map per image, and point tracks. It replaces slow pipelines (structure-from-motion, iterative optimisation) with a single feed-forward network.

**Architecture (from the paper).**

1. **Tokenisation**: each image (resized to 518 pixels on its long side) is split into 14×14 patches by a **DINO** encoder. A **camera token** and **register tokens** are added to each image. The first image has its own special tokens: it defines the **world frame** (its camera is the identity).
2. **Alternating attention**: 24 "frame-wise" attention layers (each token only sees the tokens of its own image) alternate with 24 "global" attention layers (all tokens of all images see each other). Frame-wise attention normalises per-image information, global attention moves information between views. About **1.2 billion** parameters.
3. **Heads**:
   - a **camera head** that reads the camera tokens and predicts intrinsics and extrinsics;
   - a **DPT head** (convolutional, multi-scale) that produces the dense maps, depth and point map, each with an **aleatoric uncertainty** (a per-pixel confidence);
   - a **CoTracker2-style tracking head**: it samples the DPT features of the query image at the query point, correlates them with the features of the other images, and refines the positions iteratively. It also predicts visibility and confidence.

**Training.** On a large mix of 3D datasets (Co3D, ScanNet, MegaDepth, Kubric, ADT, etc.), with losses on camera, depth, point map and tracking. Scenes are mostly **static**. When training tracking, the query is always in the **first image**.

**Strengths.** Very fast, consistent geometry across views, good poses and depth on static scenes. One model for several tasks.

**Weaknesses and pitfalls.**
- **What the paper states (Limitations section)**: the model "handles scenes with minor non-rigid motions, but fails in scenarios involving substantial non-rigid deformation". It also does not support fisheye or panoramic images, and degrades under extreme input rotations.
- **What the paper states about tracking (Sec. 4.6, Tab. 8)**: the published TAP-Vid numbers (DAVIS AJ 64.7 vs 61.8 for CoTracker) come from **CoTracker2 with the VGGT backbone, fine-tuned on Kubric**. That model is **not released**. The tracking head of the public checkpoint was not trained for dynamic videos.
- *Our interpretation*: low 2D scores with the public VGGT are therefore expected and do not contradict the paper. (Our summary `Papers/03_VGGT_Summary.md:129` wrongly claims AJ 55–65% for stock VGGT; to be fixed.)
- Memory grows quickly with the number of images: we run it on **windows** of a few frames.

**Why we study it.** It is a very strong "static" geometry model. The question is how far it holds on **dynamic** videos, in 2D (with its tracking head) and in 3D (by lifting its 2D tracks with its own depth).

### 5.2 D4RT (Dynamic 4D Reconstruction and Tracking)

**What it does.** D4RT (Google DeepMind, arXiv 2512.08924) reconstructs **dynamic** scenes from a video. Its core idea: one **query** mechanism answers every geometric question. The model is asked: "where is, in the camera frame of $t_\text{cam}$, at time $t_\text{tgt}$, the point that was at pixel $(u, v)$ of frame $t_\text{src}$?". By varying the three times, the same model gives:
- **depth** (if $t_\text{src} = t_\text{tgt} = t_\text{cam}$);
- **point maps** in a common frame ($t_\text{cam}$ fixed);
- **3D tracks** ($t_\text{tgt}$ varies for a fixed source point);
- **cameras** (by comparing points seen in two frames).

**Architecture (from the paper).**

1. **Encoder**: a 40-layer ViT-g. The video is split into spatio-temporal **tubelets** of 2 frames × 16×16 pixels. Attention alternates between local (within a frame) and global (whole video). The video is resized to a square, and an **aspect-ratio token** keeps the original format. The output is the **Global Scene Representation** $F$: a set of tokens summarising the whole video.
2. **Query encoding**: $(u, v)$ goes through **Fourier features** (sines and cosines at several frequencies, so that a network can represent fine positional detail). $t_\text{src}$, $t_\text{tgt}$ and $t_\text{cam}$ each have a learned **embedding**. An embedding of the **9×9 RGB patch** around the point in the source frame is added (local appearance).
3. **Decoder**: 8 **cross-attention** layers: the query token "queries" the tokens of $F$. **There is no self-attention between queries**: each query is decoded **independently** of the others. Advantage: millions of queries can be decoded in parallel, and the encoder runs only once per video. Output: the 3D point, plus auxiliary outputs (2D position `uv`, visibility, normal, motion, confidence).
4. **Loss**: L1 on the 3D point (normalised by the mean depth and compressed with $\operatorname{sign}(x)\log(1+|x|)$, so that distant points do not dominate), plus auxiliary losses (L1 on 2D, normals, BCE on visibility, motion).
5. **Training**: 48-frame clips at 256×256, 2,048 queries per clip, 500,000 iterations on 64 TPUs.

**Open-D4RT** (what we use). Community re-implementation (`third_party/Open-d4rt`). Checkpoint `OpenD4RT_32CLIP_9Dataset_NoAUG`: **32-frame** clips, 256×256, 1.162 billion parameters. Facts from its training configuration:
- the 2D loss (`uv_2d`) has weight **0.1** against 1.0 for 3D;
- about **63%** of the sampling weight of its 9-dataset mixture goes to **static** scenes (TartanAir, ScanNet, BlendedMVS, Co3D, MVS-Synth: 7.2 out of 11.4);
- the code separates `encode_video` (encoder) and `decode_queries` (decoder). The memory of a 32-frame clip is **4,097 tokens of dimension 1,280**: 16 time steps (32 / 2) × 16 × 16 positions (256 / 16) = 4,096, plus the aspect token.

**Videos longer than 32 frames ("anchor clips").** The model only sees 32 frames at a time. For a target frame $t$ and a source frame $s$, Open-D4RT builds a 32-frame clip containing the source frame plus the 31 frames that end at the target frame, encodes it, and decodes the queries. Each (source, window) group therefore needs a new encoder pass.

**Strengths.** Natively 3D and dynamic. One architecture for depth, points, tracks and cameras. Highly parallel decoding. The paper reports good TAPVid-3D scores (Table 4; e.g. DriveTrack 3D-AJ 25.70%, PStudio 13.80%).

**Potential weaknesses.**
- *Our hypothesis (Step 1)*: since each query is decoded independently, nothing forces the position at $t$ and at $t+1$ to be consistent. Trajectories could **jitter**. The paper does not say this.
- Decoding is **single-pass**, without iterative refinement by local correlation (unlike CoTracker or TAPIR). *Our interpretation*: pixel-level 2D precision could suffer.
- Open-D4RT is not the paper's model: its scores can differ (we measure a large gap, section 7.1).

**Why we study it.** It is the opposite of VGGT: designed for dynamic scenes and 3D, but not specialised in 2D tracking. Comparing the two shows what each design brings.

---

## 6. Our overall strategy

### 6.1 The principle: one shared evaluation framework

**Idea.** If each member wrote their own data loading and metric code, the numbers would not be comparable (a query off by one frame, a different rescaling, and the table means nothing). So we built **a single framework** that every table row must come from. Team rule: **every number in a results table comes from `scripts/evaluate.py`**.

**The building blocks** (merged into `main`, PR #3 by Mohammadreza, then extended):

1. **Loaders** (section 3): same dictionary format for 2D and 3D.
2. **Interfaces** (`src/tracking/base.py`):
   - `Tracker2D.track(video, queries) -> (tracks (T,N,2), visible (T,N))`
   - `Tracker3D.track(video, queries, intrinsics) -> (tracks (T,N,3) in per-frame camera coordinates, visible)`
   Every model and every baseline implements one of them. Trackers that need the ground truth (upper bounds) declare `needs_sample` and receive the whole sample.
3. **Metrics**: thin wrappers around the official code (section 4).
4. **`scripts/evaluate.py`**: a `TRACKERS` registry (name → function that builds the tracker on demand, so heavy dependencies are loaded only when needed). Adding a tracker = one line. The script writes one CSV row per sequence plus a `mean` row to `results/<2d|3d>/<tracker>[_<subset>].csv`.
5. **Control trackers**: `gt` (returns the ground truth: all metrics must be 1.0, which checks loaders and metrics) and `static` (does not move: performance floor).

### 6.2 Tuning separated from evaluation

The baselines have hyper-parameters (window size, thresholds…). Tuning them on the evaluation videos would be cheating (overfitting the test set). So we set aside **5 DAVIS tuning videos** (`davis_tuning.txt`) and evaluate on the **other 25** (`davis_no_tuning.txt`). `scripts/tune.py` runs a grid search ranked by AJ on the 5 videos; the best settings become the class defaults.

### 6.3 Isolating error sources

In 3D, an error can come from 2D tracking or from depth. So we build **upper bounds**: we lift the **true** 2D tracks with the estimated depth. What remains is the error due to depth alone (section 9.4). Same idea in Step 1: compare predicted jitter with ground-truth jitter before blaming the model.

### 6.4 Caching

Heavy computations are done once and stored on disk:
- DINOv3 features per video (`cache/dinov3/`, key = hash of the pixels);
- depth, intrinsics and poses estimated by VGGT or Depth Anything (`cache/depth/`);
- the D4RT encoder memory for the extension (`cache/d4rt_memory/`).

### 6.5 Team organisation

- **One branch per spec** (`docs/*_spec.md`), with owner, questions covered and dependencies. `docs/README.md` is the work plan. Reusable code goes in `src/`, experiments in `notebooks/<topic>/`. Merges into `main` through pull requests.
- **Team**: Maxime, Mohammadreza ("Mohamed"), Paul, Alexis.

| Branch | Owner | Content | State on 2026-12-16 |
|---|---|---|---|
| `feat/eval-common` | Mohammadreza | Shared evaluation framework | Merged (PR #3) |
| `feat/2d-baselines` | Maxime | 5 2D baselines + CoTracker3, tuning, results | Merged (PR #6, #9) |
| `fix/tapvid3d-official-queries` | Maxime | Official TAPVid-3D queries | Merged (PR #7) |
| `feat/depth-lifting` | Mohammadreza (with Alexis) | Depth, 2D→3D lifting, Q7 | Merged (PR #8) |
| `feat/step1-d4rt` | Mohammadreza | Step 1 for D4RT | Merged (PR #5) |
| `exp/vggt_non_rigid` | Paul | Step 1 for VGGT + VGGT 2D tracker | In progress, no PR |
| `feat/2d-models` | Alexis | D4RT 2D tracker | In progress, no PR |
| `feat/3d-tracking` | Mohammadreza | 5 3D baselines (Q8–Q10) | In progress, no PR |
| `feat/extension` | Maxime | Step 4 | In progress, pushed, no PR |

### 6.6 Decision history

- **2026-11-19**: limitations to study chosen from the papers (`Papers/`, `steps.md`).
- **2026-11-24**: new repository structure (Alexis); scripts made portable (GPU selection, relative paths).
- **2026-11-25**: work split into one branch per spec; Maxime takes `feat/2d-baselines`. Step 1 spec: for D4RT, compare jitter with the ground truth first, before blaming the model.
- **2026-11-26**: baseline hyper-parameters are tuned on 5 reserved videos, never used for evaluation (section 6.2).
- **2026-12-07**: TAPVid-3D scored with the official `queries_xyt`. Merge order: 2D baselines, then official queries, then depth lifting.
- **2026-12-10**: next-steps plan (`docs/next_steps.md`) with PR order and owners. Quick check: VGGT's AJ is not correlated with non-rigidity but is with motion amplitude (section 7.2).
- **2026-12-11**: generic `Lifted3D(tracker_2d, depth)` wrapper requested for the 3D baselines, with cached VGGT depth. PR #5 merged (both tracker registries kept). Global PR order fixed. Remote branches cleaned up.
- **2026-12-14**: team check-in. Alexis takes the task offered, on a branch from `main` with a PR. Paul pushes the window file, checks one clip against CoTracker3, and states whether the final protocol uses windows or full videos. Proposal, **rejected on 2026-12-22**: predicted intrinsics by default for the VGGT rows, true intrinsics as an ablation.
- **2026-12-16**: while waiting for Paul, Maxime takes Step 4 and Mohammadreza the 3D baselines (neither depends on Paul).
- **2026-12-16**: extension proposal A (LoRA on the D4RT decoder for 2D), with a **gate**: measure D4RT's 2D score first. Email sent to the TA.
- **2026-12-16**: gate measured (AJ 0.380 on `davis_tuning`) → proposal A goes ahead. fp16 precision validated.
- **2026-12-16**: workaround for the D4RT checkpoint memory problem (section 11). CoTracker3 offline on full DAVIS videos does not fit locally: to run on Colab.
- **2026-12-16**: training data = CoTracker3's Kubric release; sequences 0–300 downloaded in 3 parallel streams.
- **2026-12-16**: D4RT encoder cache and LoRA done and validated.
- **2026-12-22**: every 3D row lifts with the **dataset intrinsics**; VGGT's predicted intrinsics become an ablation row. Reason: on Juggle, VGGT's focal length is 43% too long, and this alone brings 3D-AJ from 0.185 down to 0.020 even with perfect 2D tracks.
- **2026-12-26**: Q6 protocol: full DAVIS videos, first-visible queries, the 25 videos of `davis_no_tuning`. The evaluation on windows is dropped for Q6.
- **2026-12-27**: the repo is cleaned up after Step 3 and before the report.

---

## 7. Step 1: a subset that exposes a flaw (Q1, Q2)

### 7.1 D4RT: jittery 3D trajectories — **DONE** (PR #5, Mohammadreza)

#### 7.1.1 First analysis on WorldTrack (2026-11-21, preliminary)

Before the shared framework existed, Mohammadreza evaluated Open-D4RT on two WorldTrack sequences (Tennis from PStudio, Apartment from ADT) with the St4RTrack protocol (`results/d4rt_analysis.md`).

| Sequence | Frames | Global APD ↑ | EPE ↓ |
|---|---:|---:|---:|
| Tennis | 8 | 0.841 | 0.134 |
| Tennis | 32 | 0.828 | 0.136 |
| Tennis | 64 | 0.783 | 0.170 |
| Apartment | 8 | 0.595 | 0.344 |
| Apartment | 32 | 0.568 | 0.420 |
| Apartment | 64 | 0.543 | 0.444 |

Candidate issues, all **preliminary**:
- **Degradation with length**: APD drops and EPE rises from 8 to 64 frames, on both sequences. Beyond 32 frames, the anchor-clip mechanism kicks in. But the number of scored frames also changes, so the drop cannot be attributed to that mechanism alone.
- **Spatially concentrated errors** (Apartment, 64 frames, 295 queries): per-point EPE is strongly correlated with the initial world coordinate $Y$ ($r = -0.89$) and $Z$ ($r = 0.80$); the "high Z" half has 4.2 times the EPE. No causal link established.
- **Static vs dynamic**: only 2 dynamic queries, so nothing conclusive.
- **Occlusions**: no evidence that occlusion is a failure mode.
- With the official metrics (without the official median scaling, pre-aligned predictions) on Apartment, 64 frames: 3D-AJ 3.04%, APD_3D 5.71%, OA 93.78%.

These numbers are **not comparable** with the paper (other protocol, other alignment). Hence what follows.

#### 7.1.2 Hypothesis and final protocol

- **Paper fact**: the decoder has no self-attention between queries; each query is decoded independently.
- **Our hypothesis**: without temporal coupling, trajectories can jitter or drift.
- **Protocol**: a few TAPVid-3D sequences (3 short DriveTrack clips, 24–25 frames, 256 official queries each; PStudio `basketball_22`, 150 frames, 87 queries), scored on **raw** predictions with the official median scaling. The D4RT 3D wrapper queries with $t_\text{cam} = t_\text{tgt}$ (per-frame camera frame, the benchmark convention) and returns `tracks_xyz_local`. The `gt` tracker gives 100% everywhere.

#### 7.1.3 Pipeline audit

Given the gap with the paper, the pipeline was checked point by point:
- **Reference frame**: we score in the per-frame camera frame, not in the frame-0 reference.
- **Intrinsics**: the true intrinsics are not given to D4RT; they are only used for the metric thresholds, with the same rescaling as the official code.
- **Coordinates**: queries $(x,y,t) \to (t,x,y)$ in file order; pixels normalised by $(W-1, H-1)$ and clipped to $[0,1]$; video resized to 256×256 with the original aspect token. 3 queries slightly outside the image were clipped to the border.
- **Reproducibility**: cached predictions identical to a fresh run.

**No bug found.** The gap with the paper remains **unexplained**.

#### 7.1.4 Official results

| Sequence | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| DriveTrack clip `…Tp7NN…` | 5.73% | 10.56% | 89.06% |
| DriveTrack clip `…E1nh…` | 0.00% | 0.00% | 93.28% |
| DriveTrack clip `…5AKc…` | 2.03% | 3.73% | 86.23% |
| **DriveTrack mean (3 clips)** | **2.59%** | **4.76%** | **89.52%** |
| PStudio `basketball_22` | 9.29% | 15.00% | 81.57% |

| Comparison | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| DriveTrack, D4RT paper (Table 4) | 25.70% | 34.50% | 87.50% |
| DriveTrack, our Open-D4RT (3 clips) | 2.59% | 4.76% | 89.52% |
| PStudio, D4RT paper | 13.80% | 18.60% | — |
| PStudio, our Open-D4RT (`basketball_22`) | 9.29% | 15.00% | 81.57% |

*What it means*: OA is good (D4RT knows when a point is visible), but the 3D position is very inaccurate, especially on DriveTrack. Our conclusions therefore apply to **Open-D4RT**, not necessarily to the paper's D4RT.

#### 7.1.5 The jitter test

Jitter (section 4.4) computed in the world frame (using the sequence poses), after one global scale alignment. "Static" points = maximum displacement around their median position ≤ 5 cm, otherwise "moving".

| DriveTrack clip | Category | Points | Predicted jitter | GT jitter | Excess |
|---|---|---:|---:|---:|---:|
| `…Tp7NN…` | Moving | 253 | 0.1752 | 0.0107 | 0.1644 |
| `…E1nh…` | Moving | 250 | 0.1533 | 0.0030 | 0.1503 |
| `…E1nh…` | Static | 2 | 0.0623 | 0.0021 | 0.0602 |
| `…5AKc…` | Moving | 241 | 0.1669 | 0.0023 | 0.1646 |

On PStudio (fixed camera, no per-frame poses), in the camera frame: predicted jitter 0.0466 vs 0.0068 true, i.e. **6.9 times** the ground truth.

Control: on these short clips (≤ 32 frames), there is no window stitching, and a fresh run gives exactly the same trajectories. The jitter does not come from anchor clips.

#### 7.1.6 Qualitative examples (Q2)

Three world-frame figures (`results/3d/figures_step1/`), on points chosen for their high excess jitter (illustrative, not representative):
1. DriveTrack `…Tp7NN…`, point 81 (sequence: 3D-AJ 5.73%): the prediction oscillates and stays offset from the smooth true trajectory.
2. DriveTrack `…E1nh…`, point 61 (3D-AJ 0.00%, OA 93.28%): the position diverges while visibility is well predicted.
3. DriveTrack `…5AKc…`, point 240 (3D-AJ 2.03%): the prediction moves away from the ground truth over time.

#### 7.1.7 Answer to Q1 and strength of evidence

- **Established**: on the clips tested, predicted trajectories jitter much more than the ground truth (about 16 to 70 times on DriveTrack moving points, 6.9 times on PStudio).
- **Not established**: the cause. Independent decoding is a **plausible** explanation (nothing links two frames), but it is not proven.
- **Strength of evidence**: 4 sequences, retrospective selection of the short DriveTrack clips. Unexplained gap with the paper.

### 7.2 VGGT: non-rigid motion in 2D — **IN PROGRESS** (Paul, branch `exp/vggt_non_rigid`)

**Claim tested (VGGT paper, Limitations)**: "fails in scenarios involving substantial non-rigid deformation".

**Spec protocol.** Two groups of DAVIS videos, non-rigid (dance, breakdance, parkour, judo…) and rigid (vehicles…), with an **objective criterion**: a rigidity score computed on the true tracks, the variance over time of pairwise distances between visible points of the object (a rigid motion keeps these distances constant). Same protocol for both groups. **CoTracker3 on the same windows is the control**: if CoTracker3 also drops on the non-rigid group, the gap comes from video difficulty, not from VGGT.

**How Paul runs VGGT in 2D** (also the Q3 answer for VGGT, section 8.1.1): 20-frame windows anchored on the query frame, without overlap; forward tracking (and optionally backward); visibility = $\text{vis} \times \text{conf} > 0.1$ (tuned on the tuning set: AJ 14.21% vs 14.20% for vis > 0.5, i.e. a tie).

**Current results** (134 windows of 6 to 20 frames over the 30 videos, CoTracker3 on the same windows):

| Tracker | AJ | APD | OA |
|---|---:|---:|---:|
| VGGT (public tracking head) | 0.304 | 0.442 | 0.669 |
| CoTracker3 (same windows) | 0.748 | 0.858 | 0.917 |

Per video, VGGT ranges from AJ ≈ 0.03 (scooter-black, horsejump-high) to 0.88 (blackswan). On full tuning-set videos with 20-frame windows: AJ 0.142.

**Our quick check (2026-12-10)**: the Spearman correlation between VGGT's AJ and the non-rigidity score is weak and not significant ($\rho = -0.22$, $p = 0.24$). With **motion amplitude** it is stronger and significant ($\rho = -0.47$, $p = 0.009$). *Our interpretation*: VGGT seems to fail mostly when things move fast, and the "non-rigid" claim is only weakly supported by our data. This should be reported as such in Q1.

**What remains**: merging the branch (the module `src/datasets/selection.py` is not on the remote branch yet, and a `fcntl` dependency only works on Linux), finalising the subset lists, producing the 3 commented qualitative examples.

---

## 8. Step 2: 2D tracking (Q3 to Q6)

### 8.1 Q3: 2D tracking with VGGT and D4RT

#### 8.1.1 VGGT 2D — **IN PROGRESS** (Paul)

`VGGTTracker2D` wrapper around the public tracking head, 20-frame windows anchored on the query (section 7.2). Result on the 134 short windows of Step 1: AJ 0.304. Result on `davis_no_tuning` (full videos, the Q6 protocol): AJ 0.247. Mohammadreza's older VGGT tracker (chained 8-frame windows, used for 3D) gives a 2D AJ of 0.200 on Juggle (section 9.4).

#### 8.1.2 D4RT 2D — **IN PROGRESS** (Alexis for the tracker, Maxime for the measurement)

**How.** `D4RTTracker2D` (branch `feat/2d-models`) uses the decoder's **native 2D output**, `uv_2d`: for each query, with $t_\text{cam} = t_\text{tgt}$, the decoder predicts the normalised position $(u, v) \in [0,1]^2$ in the target frame; it is converted back to pixels by multiplying by $(W-1, H-1)$ (the same normalisation as Open-D4RT's training targets, checked in the code). Visibility comes from the `visibility` output (sigmoid of the logit > 0.5). Videos longer than 32 frames go through anchor clips.

**Measurement (the extension "gate")**, on `davis_tuning`, fp16 precision:

| Sequence | AJ | APD | OA |
|---|---:|---:|---:|
| horsejump-high | 0.298 | 0.381 | 0.981 |
| camel | 0.324 | 0.417 | 0.962 |
| cows | 0.515 | 0.590 | 0.995 |
| bike-packing | 0.321 | 0.464 | 0.850 |
| india | 0.442 | 0.562 | 0.921 |
| **Mean** | **0.380** | **0.483** | **0.942** |

fp16 vs fp32 on horsejump-high: AJ 0.2983 vs 0.2981 (no meaningful difference); 32 s vs 99 s; peak GPU memory 7.0 GB.

*Reading*: LK reaches 0.465 on the same 5 videos (with an advantage, since it was tuned on them). D4RT is thus **below LK** in AJ but has **the best OA of all our trackers**. Its problem is **position accuracy**, not visibility. These are tuning videos: this number serves the decision, not the final table. **On `davis_no_tuning`, D4RT gets AJ 0.309 and OA 0.766: the OA advantage seen here does not hold on the 25 evaluation videos.**

### 8.2 Q4: the 2D baselines — **DONE** (PR #6 and #9, Maxime)

Code: `src/models/baselines/`. Each class has a docstring explaining its method.

#### 8.2.1 Pyramidal Lucas-Kanade (LK)

**Theory.** Lucas-Kanade (1981) estimates the displacement $\mathbf{d} = (d_x, d_y)$ of a small image window between two frames.

1. **Brightness constancy**: the point keeps the same intensity, $I_{t+1}(\mathbf{x} + \mathbf{d}) = I_t(\mathbf{x})$.
2. **First-order Taylor expansion**: $I_{t+1}(\mathbf{x}+\mathbf{d}) \approx I_{t+1}(\mathbf{x}) + \nabla I \cdot \mathbf{d}$, hence $I_x d_x + I_y d_y + I_t = 0$ with $I_t = I_{t+1} - I_t$. One equation for two unknowns: this is the **aperture problem** (on an edge, only the displacement perpendicular to the edge can be measured).
3. **Neighbourhood assumption**: all pixels of a window $W$ around the point share the same $\mathbf{d}$. Least squares:
$$\min_{\mathbf{d}} \sum_{\mathbf{x}\in W}\big(\nabla I(\mathbf{x})\cdot\mathbf{d} + I_t(\mathbf{x})\big)^2 \;\Rightarrow\; G\,\mathbf{d} = \mathbf{b}, \quad G = \sum_W \begin{pmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2 \end{pmatrix}, \quad \mathbf{b} = -\sum_W \begin{pmatrix} I_xI_t \\ I_yI_t \end{pmatrix}$$
$G$ is the **structure tensor**. It must be well conditioned (two large eigenvalues): LK works on textured corners and fails on flat regions and edges.
4. **Iterations** (Newton-like): the window is moved by $\mathbf{d}$ and the system is solved again, until the update is small (`eps`) or `max_iters` is reached.
5. **Pyramid**: the Taylor expansion only holds for small displacements (a few pixels). A pyramid of images downsampled by 2 is built. $\mathbf{d}$ is estimated at the coarsest level (where a 32-pixel displacement becomes 4 pixels), then multiplied by 2 and refined at each level down to full resolution (*coarse to fine*).

**Our implementation** (`lk.py`, on OpenCV's `cv2.calcOpticalFlowPyrLK`):
- Queries sharing the same query frame are tracked together, **frame to frame** forward ($t \to t+1 \to t+2…$). Frames before the query are not scored in *first* mode and are filled with the query position.
- **Visibility via a forward-backward test**: the point is tracked from $t$ to $t+1$, then back from $t+1$ to $t$. If it does not land within `fb_threshold` pixels of the start, the track is unreliable. The point is visible if LK converged both ways, the forward-backward error is below the threshold, and the point is inside the image.
- Tracking continues from the predicted position even when the point is marked occluded, so that it can lock back on later.
- Chosen settings: 21 px window, 3 pyramid levels, 2 px forward-backward threshold. (In the grid, this configuration is 0.001 AJ below the best point, 21/4/1.0, with a better OA.)

**Strengths and weaknesses**: sub-pixel precision, no learning. But **drift** accumulates, and LK cannot recover a point after an occlusion.

#### 8.2.2 DINOv3: the shared features

**Theory.** DINOv3 (Meta, 2025) is a Vision Transformer trained **without labels** (self-supervision by self-distillation: a student network learns to reproduce the outputs of a teacher network on augmented views of the same image). It splits the image into 16×16-pixel patches and outputs one vector per patch that describes the local content, fairly stable under appearance changes. We use the small distilled version `facebook/dinov3-vits16-pretrain-lvd1689m` (gated on Hugging Face: the licence must be accepted).

**Extraction** (`dino_features.py`):
- Each frame is resized so that its sides are multiples of 16 (DAVIS: 480×848, a 30×53 patch grid), then normalised with ImageNet statistics.
- The last-layer patch tokens are kept (CLS and register tokens are dropped) and **L2-normalised** (norm 1). The dot product between two vectors is then the **cosine similarity**, between −1 and 1.
- Cached per video (key = hash of the pixels), shared by the 4 DINOv3 baselines.

**Shared operations:**
- **Descriptor of a point**: the feature grid bilinearly interpolated at the exact point position (`grid_sample`), renormalised.
- **Similarity map**: cosine similarity between the descriptor and every patch of the frame, i.e. a $30\times53$ map.
- **Search**: global (whole frame) or local (square of radius $r$ patches around a centre).
- **Soft-argmax refinement**: the grid has a 16 px precision, too coarse. Around the best patch, on a 3×3 neighbourhood, weights $w_k = \operatorname{softmax}(s_k / \tau)$ are computed and the position is $\sum_k w_k\, \mathbf{c}_k$ ($\mathbf{c}_k$ = centre of patch $k$, $\tau$ = temperature, 0.01). It is a similarity-weighted barycentre, which gives a sub-patch position.
- To set the range of the visibility thresholds: over 14 DAVIS videos, the best-match similarity has a median of 0.91 for visible points and 0.81 for occluded ones. Hence grids between 0.7 and 0.9.

#### 8.2.3 DINOv3 similarity (`dino_sim`)

- Descriptor fixed once and for all in the query frame.
- In each later frame: **global** search for the most similar patch, refined by soft-argmax.
- Visible if the best similarity ≥ 0.85.
- Frames are processed **independently**: no drift, and a point can be found again after an occlusion. But nothing prevents **jumps** to a similar-looking part (left and right leg), and precision is limited by the 16 px grid.

#### 8.2.4 DINOv3 prototype (`dino_proto`)

The assignment does not define "prototype". Our definition:
1. **Initialisation**: normalised mean of the features on a 3×3 neighbourhood around the query (the tuning chose a zero neighbourhood: the starting prototype is the query feature).
2. **Search**: global, as in `dino_sim`.
3. **Update**: if the match is very confident (similarity ≥ 0.95), the prototype moves towards the matched feature with an **exponential moving average**: $\mathbf{p} \leftarrow \operatorname{normalise}\big((1-m)\,\mathbf{p} + m\,\mathbf{f}\big)$ with $m = 0.02$.
- Idea: follow slow appearance changes (rotation, lighting). Risk: drift if a wrong match is accepted.

#### 8.2.5 LK + DINOv3 (`lk_dino`)

LK for precision, DINOv3 to detect and fix its failures. At each step:
1. **LK step** with its own tests (convergence, forward-backward, inside the image).
2. **Appearance check**: the DINOv3 feature at the new position must still look like the query (similarity ≥ 0.85). This test catches LK sliding onto another surface, which LK alone cannot see.
3. If either test fails: **DINOv3 re-localisation** in a window of 5 patches around the previous position. If the best similarity passes the threshold, the point jumps there and stays visible; otherwise it is marked occluded and keeps its position.

#### 8.2.6 DINOv3 + constant velocity (`dino_cv`)

- **Prediction**: $\hat{\mathbf{x}}_t = \mathbf{x}_{t-1} + \mathbf{v}$, where $\mathbf{v}$ is the last observed displacement ($\mathbf{v} = 0$ at the start).
- **Local search** in a square of 6 patches around $\hat{\mathbf{x}}_t$, which prevents jumps to distant parts.
- If found (similarity ≥ 0.75): the point moves there and $\mathbf{v}$ is updated. Otherwise: it is marked occluded and **coasts** ($\mathbf{v}$ unchanged, clipped to the image), so it can be found again if it reappears along its path.
- An abrupt change of direction breaks the model. During tuning, the score kept rising with the window size (closer to a global search): *our interpretation*, the motion model brings little on DAVIS.

#### 8.2.7 CoTracker3

**Theory** (Karaev et al., 2024). Learned tracker, state of the art at the time of the project:
- convolutional features of each frame (1/4 resolution);
- for each track, **correlation features** between the point's appearance and the neighbourhood of its current position, at several scales;
- a **transformer** that alternates attention over time (along a track) and attention across tracks (neighbouring points help each other: **joint** tracking);
- **iterative refinement**: at each iteration the transformer corrects positions, visibility and confidence, then the correlations are recomputed;
- trained on Kubric (synthetic), then on real videos with **pseudo-labels** produced by other trackers.
- **Offline** version: sees the whole video at once (forward and backward tracking).

**Our wrapper**: `src/tracking/cotracker.py`, model `cotracker3_offline` through `torch.hub`. On full DAVIS videos it does not fit in an 8 GB GPU (memory spills into RAM on Windows); the full-video scores (same protocol as the baselines) were added on 2026-12-11.

### 8.3 Hyper-parameter tuning

`scripts/tune.py`, full grid, ranked by AJ on `davis_tuning`.

| Tracker | Grid | Chosen | Best AJ / APD / OA (tuning) |
|---|---|---|---|
| `lk` | window {15, 21, 31} × levels {2, 3, 4} × FB threshold {1, 2, 4} | 21 / 3 / 2.0 | 0.465 / 0.601 / 0.832 |
| `dino_sim` | vis. threshold {0.7…0.9} × τ {0.01, 0.02} | 0.85 / 0.01 | 0.378 / 0.507 / 0.879 |
| `dino_proto` | vis. × upd. threshold × momentum × neighbourhood | 0.85 / 0.95 / 0.02 / 0 | 0.361 / 0.485 / 0.884 |
| `lk_dino` | sim. threshold {0.6…0.85} × radius {3, 5, 8} | 0.85 / 5 | 0.496 / 0.634 / 0.893 |
| `dino_cv` | vis. threshold × radius | 0.75 / 6 | 0.355 / 0.460 / 0.866 |

### 8.4 Q6: 2D table — **DONE**

On `davis_no_tuning` (25 videos, query-first, full videos):

| Tracker | AJ | APD (<δ_avg) | OA |
|---|---:|---:|---:|
| CoTracker3 | **0.607** | **0.755** | **0.873** |
| LK + DINOv3 | 0.411 | 0.537 | 0.763 |
| LK | 0.351 | 0.523 | 0.746 |
| DINOv3 similarity | 0.312 | 0.453 | 0.763 |
| DINOv3 prototype | 0.309 | 0.449 | 0.767 |
| DINOv3 + constant velocity | 0.291 | 0.433 | 0.799 |
| Static (floor) | 0.077 | 0.155 | 0.729 |
| D4RT | 0.309 | 0.473 | 0.766 |
| VGGT | 0.247 | 0.356 | 0.607 |

Reference: `results/2d/table.csv`, commented in [step2_analysis.md](../results/step2_analysis.md).

**What it shows:**
- **CoTracker3 clearly dominates**: it is the only tracker trained specifically for this task, and it combines local correlation, iterative refinement and joint tracking.
- **LK + DINOv3 is the best non-learned baseline** (+0.06 AJ over LK): the two are complementary (LK precise but drifts; DINOv3 robust but coarse).
- **LK beats the pure DINOv3 methods** in AJ and APD: sub-pixel precision matters a lot for the 1 and 2 px thresholds. Pure DINOv3 methods are limited by the 16 px grid (about 5 px in the 256×256 image).
- **The prototype brings nothing** over plain similarity: appearance changes on DAVIS are either too slow to matter or too fast for a cautious update.
- **Constant velocity has the worst AJ of the hand-made baselines but their best OA**: its local search avoids distant false detections (fewer false positives), but loses the point when it changes direction.
- The OA of every baseline (0.75–0.80) is close to the floor (0.73): knowing when a point is hidden remains hard without learning.

**Quick test subset** `davis_test` (goat, breakdance): same order, CoTracker3 0.688, LK + DINOv3 0.445, LK 0.410; `gt` = 1.0 everywhere (framework checked).

### 8.5 Q5: predictions of all methods on the same example — **NOT DONE YET**

---

## 9. Step 3: 3D tracking (Q7 to Q10)

### 9.1 The problem

A 2D track does not give depth. To go to 3D we need:
1. a **depth** per pixel and per frame (estimated, since there is only one camera);
2. the camera **intrinsics**, to turn a pixel + a depth into a 3D point;
3. the camera **poses**, as soon as we want to reason in a common frame (e.g. a 3D constant-velocity model: a static point seems to move when the camera moves).

### 9.2 Depth estimation — **DONE** (PR #8)

`DepthEstimator` interface (`src/models/depth/base.py`): for a video, returns `depth` $(T,H,W)$, `intrinsics` $(T,4)$ and `cam_to_world` $(T,4,4)$ with the first pose equal to the identity.

**VGGT as an estimator** (`vggt_depth.py`): model `facebook/VGGT-1B`, images resized to 518 px on the long side (multiple of 14), fp16 precision. We read the depth head and the camera head, bring depth and intrinsics back to the original resolution, and invert the extrinsics (world → camera) to get `cam_to_world`.

**Depth Anything 3** (`depth_anything.py`): model `depth-anything/DA3-SMALL`, which also predicts depth, intrinsics and poses. Same interface.

**Stitched-window algorithm** (for both): VGGT cannot process 300 frames at once. The video is split into **8-frame windows with 2 frames of overlap** (step of 6). Each window has its own scale and its own frame (its first frame is the identity). To stitch a new window to the previous one:
1. **Scale**: on the 2 shared frames, $s = \operatorname{median}\big(\text{depth}_\text{old} / \text{depth}_\text{new}\big)$ over valid pixels. Depth and translations of the new window are multiplied by $s$.
2. **Frame**: let $A$ be the already known pose of the first shared frame, and $P_0$ its pose in the new window. $T = A\,P_0^{-1}$ is applied to every pose of the new window ($P \leftarrow T P$), which brings it into the global frame.
3. The shared frames of the new window are dropped and the rest is concatenated.
4. At the end, all poses are expressed relative to frame 0.

*Known weakness*: small scale or pose errors accumulate from window to window (drift), and the official median only corrects one global factor.

**Cache** (`cache.py`): the result is stored in `cache/depth/<estimator>/<sequence>.npz`.

### 9.3 2D → 3D lifting — **DONE** (PR #8)

**Algorithm** (`src/tracking/lifting.py`, `lift_tracks`). For each frame $t$ and each track:
1. **Bilinear depth sampling** at the sub-pixel position $(u, v)$: with $x_0 = \lfloor u \rfloor$, $y_0 = \lfloor v \rfloor$, $d_x = u - x_0$, $d_y = v - y_0$:
$$Z = (1-d_x)(1-d_y)\,D[y_0,x_0] + d_x(1-d_y)\,D[y_0,x_0+1] + (1-d_x)d_y\,D[y_0+1,x_0] + d_xd_y\,D[y_0+1,x_0+1]$$
2. **Back-projection** with the pinhole model:
$$X = \frac{(u - c_x)\,Z}{f_x}, \qquad Y = \frac{(v - c_y)\,Z}{f_y}, \qquad Z = Z$$
3. **Occlusions**: the depth read at the position of an occluded point is that of the occluding object, hence wrong. During an occlusion (or outside the image), the **last valid depth** of the point is kept. Before the first valid observation, the output is NaN.
4. The result is in the **per-frame camera frame**, the benchmark convention. `camera_to_world` / `world_to_camera` functions exist for methods that need the world frame.

**Exact test**: true 3D points are projected to 2D, then lifted with the true depth. 3D-AJ, APD_3D and OA all equal 1.0 (`tests/test_lifting.py`). The lifting is mathematically correct.

### 9.4 Q7: adapting VGGT to 3D — **DONE**

**Method**: VGGT 2D tracks + VGGT depth + dataset intrinsics → `lift_tracks` (VGGT's predicted intrinsics are an ablation since 2026-12-22).

**Upper bound (true 2D tracks + estimated depth)** on `tapvid3d_test`: the true 3D tracks are projected to 2D with the true intrinsics, lifted with the estimated depth, and the true visibility is kept. The remaining error comes **only from depth**.

| Sequence | Depth | 3D-AJ | APD_3D | OA |
|---|---|---:|---:|---:|
| Apartment | VGGT | 0.154 | 0.252 | 1.000 |
| Juggle | VGGT | 0.185 | 0.286 | 0.999 |
| **Mean** | **VGGT** | **0.169** | **0.269** | 0.999 |
| Apartment | Depth Anything 3 | 0.122 | 0.199 | 1.000 |
| Juggle | Depth Anything 3 | 0.051 | 0.093 | 0.999 |
| **Mean** | **Depth Anything 3** | **0.086** | **0.146** | 0.999 |

(OA ≈ 1 comes from the true visibility, not from the model.)

**Temporal scale stability** (RSD, earlier diagnostic):

| Sequence | VGGT | Depth Anything 3 |
|---|---:|---:|
| Apartment | 10.20% | 12.04% |
| Juggle | 5.43% | 10.75% |

**What it means:**
- Even with **perfect** 2D tracking, VGGT depth caps 3D-AJ at 0.17. 3D thresholds are very strict, and depth error dominates.
- **VGGT gives better depth than DA3-SMALL** here, especially on Juggle (a moving person), and a more stable scale over time. So VGGT depth is used for the 3D baselines.
- Scale drift (5–12%) cannot be corrected by the global median.
- Limited evidence: 2 sequences.

**End-to-end VGGT (older implementation, historical result).** Mohammadreza's `vggt_3d` tracker groups queries by query frame and tracks forward and backward through chained 8-frame windows, then lifts with the cached VGGT depth. On Juggle (Colab T4, 2 h 40 min):

| Juggle | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| End-to-end VGGT (older version) | 0.015 | 0.029 | 0.895 |
| VGGT upper bound | 0.185 | 0.286 | 0.999 |

The 2D tracks recovered from this run have a 2D AJ of 0.200 (*strided* mode, because 458 queries have visible frames before their query frame). Apartment: interrupted after 6 groups out of 281 (estimate: about 30 h for both sequences on an RTX 3050). This result used VGGT's predicted intrinsics and is **replaced** by runs with the dataset intrinsics: 3D-AJ 0.050 on Juggle and 0.056 on Apartment. The 2D tracking is still the chained one: whether to switch to `VGGTTracker2D` is an open point of [next_steps.md](next_steps.md).

### 9.5 Q8: the 5 3D baselines — **DONE** (Mohammadreza, #16)

**General method**: a `Lifted3D` wrapper takes any 2D tracker and:
1. tracks **both ways** (normal video, then reversed video), because TAPVid-3D's official queries are not all at the start of the video;
2. lifts the tracks with the cached VGGT depth and the dataset intrinsics;
3. returns tracks in the per-frame camera frame (the world frame is only used for visualisation).

**DINOv3 + depth + constant velocity** (`dino_cv_3d`): the baseline that really needs the poses. Each query is lifted to 3D in its own frame, then moved to the **world frame** with `cam_to_world`. Constant velocity is kept **in 3D, in the world frame** (a velocity in pixels would mix camera motion and object motion). At each frame, the predicted 3D point is moved into the target camera frame, projected with its intrinsics, and DINOv3 searches only within 6 patches of that projection. Same procedure both ways.

**Old results on `tapvid3d_test`** (VGGT depth **and VGGT's predicted intrinsics**). They are replaced by the Q10 table (section 9.7) and must not be quoted, except as the ablation:

| Tracker | Apartment 3D-AJ | Juggle 3D-AJ | Mean 3D-AJ | Mean APD_3D | Mean OA |
|---|---:|---:|---:|---:|---:|
| CoTracker3 + depth | 0.080 | 0.021 | **0.051** | **0.085** | **0.922** |
| LK + DINOv3 + depth | 0.043 | 0.019 | 0.031 | 0.057 | 0.866 |
| DINOv3 + depth | 0.036 | 0.018 | 0.027 | 0.053 | 0.863 |
| DINOv3 + depth + 3D constant velocity | 0.036 | 0.018 | 0.027 | 0.055 | 0.841 |
| LK + depth | 0.021 | 0.020 | 0.020 | 0.048 | 0.769 |
| VGGT 3D | 0.040 | 0.015 | 0.027 | 0.069 | 0.766 |

**Reading:**
- Same ranking as in 2D: CoTracker3 first, then LK + DINOv3.
- On Apartment, CoTracker3 + depth reaches 0.080, about half the upper bound (0.154): half of the achievable score is lost by 2D tracking.
- On Juggle, every tracker is around 0.02 while the upper bound is 0.185. **Cause found on 2026-12-21**: VGGT's predicted focal length. With the dataset intrinsics, CoTracker3 + depth reaches 0.160 on Juggle.
- Q9 figure: `results/3d/q9_juggle_5.png`.

### 9.6 D4RT row on `tapvid3d_test` — **DONE**

Native 3D output, without the dataset intrinsics: 3D-AJ 0.028 on Apartment and 0.097 on Juggle. With its own 2D output and depth lifted with the dataset intrinsics, like the baselines: 0.043 and 0.162. (The Step 1 D4RT numbers are on other sequences.)

### 9.7 Q9 (shared figure with VGGT and D4RT) and Q10 (full table) — **DONE**

| Tracker | Apartment 3D-AJ | Juggle 3D-AJ | Mean 3D-AJ | Mean APD_3D | Mean OA |
|---|---:|---:|---:|---:|---:|
| CoTracker3 + depth | 0.123 | 0.160 | **0.142** | **0.223** | **0.922** |
| LK + DINOv3 + depth | 0.062 | 0.130 | 0.096 | 0.162 | 0.866 |
| DINOv3 + depth + 3D constant velocity | 0.050 | 0.105 | 0.077 | 0.137 | 0.841 |
| DINOv3 + depth | 0.050 | 0.104 | 0.077 | 0.134 | 0.863 |
| LK + depth | 0.027 | 0.127 | 0.077 | 0.143 | 0.769 |
| D4RT, dataset intrinsics | 0.043 | 0.162 | 0.103 | 0.161 | 0.918 |
| D4RT, native 3D (no dataset intrinsics) | 0.028 | 0.097 | 0.063 | 0.102 | 0.918 |
| VGGT 3D | 0.056 | 0.050 | 0.053 | 0.124 | 0.766 |

The analysis, the Q9 figure and the limits are in [step3_analysis.md](../results/step3_analysis.md).

---

## 10. Step 4: the extension (Q11 to Q14)

Branch `feat/extension` (Maxime), spec `docs/extension_spec.md` on that branch. Pushed to GitHub, no PR.

### 10.1 Choice of the extension — **DONE**

**Chosen direction**: number 2 of the assignment, "improve D4RT for 2D tracking".

**Why** (Q11):
- **Measurement**: D4RT has the best OA of all our trackers (0.942) but an AJ (0.380) below LK. The problem is **localisation**, not visibility (section 8.1.2).
- **Likely reasons** (*our interpretation*, based on facts):
  - in Open-D4RT's config, the 2D loss weighs only 0.1 against 1.0 for 3D: the 2D output is auxiliary;
  - 63% of the training data are static scenes;
  - the decoder answers in one pass, without iterative refinement by local correlation.
- **Colab feasibility**: the architecture separates encoder (about 1 billion parameters) and decoder. The frozen encoder output can be **cached**, and only a small number of decoder parameters trained with **LoRA** and **AMP**: exactly the assignment's constraints.

**Experimental question**: is D4RT's 2D tracking limited by **how the decoder reads** the scene representation (which a small decoder fine-tune can fix), or by **what the frozen encoder stored** (which a decoder fine-tune cannot fix)?

**Planned experiments** (Q13), all evaluated with `scripts/evaluate.py` under the same protocol as the other rows of the 2D table:

| Row | What changes |
|---|---|
| `d4rt` | Stock D4RT, native 2D output |
| `d4rt_heads` | Only the `uv_2d` and `visibility` heads are trained |
| `d4rt_lora_r8`, `d4rt_lora_r16` | LoRA on the decoder (rank 8 or 16) + heads |

Plus a 3D check of the fine-tuned model on our TAPVid-3D subset (does the 2D gain cost 3D accuracy?).

**Planned reading grid** (Q14):
- if `d4rt_heads` already closes most of the gap, the 2D information is already in the decoder output and only the readout was weak;
- if only LoRA helps, the decoder's attention over the memory was the limit;
- if nothing helps, the frozen encoder memory lacks fine 2D detail, which supports the "no iterative local correlation" argument.

**Discarded alternative** (proposal B): fine-tune VGGT's tracking head. Its input features (4 aggregator layers, 2,048-dimensional tokens, 1,369 patches per frame) take about 20 MB per frame in fp16: a cache about 100 times heavier than for D4RT. It also depends on Paul's VGGT tracker.

**TA**: proposal sent by email on 2026-12-16, answer pending.

### 10.2 Training data: Kubric — **IN PROGRESS** (download)

**What Kubric is.** Kubric (Greff et al., CVPR 2022) generates **synthetic** videos: random 3D objects fall and bounce (PyBullet physics engine), rendered with Blender. Since the whole scene is known, point tracks are **perfect**, with exact occlusions. It is the standard training set for trackers (TAP-Net, CoTracker, and VGGT's tracking head in the paper).

**Source**: the CoTracker3 team's release on Hugging Face (`facebook/CoTracker3_Kubric`, Apache-2.0 licence, not gated). About 5,870 archives of about 320 MB. Each archive has 120 PNG frames at 512×512, the 2D tracks `(32768, 120, 2)` and a `visibility` array. **Verified pitfall**: despite its name, that array is an **occlusion** flag (true for 28% of points, and true for every point outside the image). Why this source: ready-made 2D tracks, instead of regenerating MOVi-F (about 552 GB).

**Rule**: we **never** train on DAVIS, Kinetics or TAPVid-3D, which are our evaluation sets.

**Preparation algorithm** (`scripts/prepare_kubric.py`):
1. Streams each archive and reads frames, tracks and occlusion **in memory**. The `.npy` files are loaded with `allow_pickle=False` (downloaded data is untrusted; a pickle can run code). Visibility = not(occlusion). A truncated download is detected and retried.
2. For each **frame stride** $k \in \{1, 2, 3\}$ (one frame out of $k$, to vary the per-frame motion amplitude): picks a random start and extracts **32 frames** (the checkpoint's clip size).
3. Resizes to **256×256** (`cv2.INTER_AREA`, the right filter for downscaling).
4. Keeps tracks visible at least once in the clip, and samples at most **1,024** of them.
5. Normalises positions: $u = x / 511$ (same $(W-1)$ convention as D4RT).
6. Writes one `.npz` per clip to `data/kubric/{train,val}/`, then one `.done` file per sequence (resumable after an interruption).
7. **Validation** = one sequence out of 20 (split **by sequence**, so that no validation clip shares a scene with training).

The loader `src/datasets/kubric.py` (`KubricClips`) lists the clips of finished sequences and returns the video, the positions $(N, T, 2)$ and the visibility $(N, T)$.

**Checks**: control image (tracks follow the objects); 5-sequence test (about 64 s per sequence, correct shapes). Sequences 0 to 300, download in progress in 3 parallel streams.

### 10.3 Loading Open-D4RT without crashing the machine — **DONE**

**The problem.** The checkpoint is **14 GB**: 4.65 GB of weights + optimiser state (Adam keeps two moments per parameter) + training state. Loading it fully into RAM, then building the model (which allocates its own random weights), doubles or triples memory. On a 16 GB laptop, it crashes.

**Techniques used** (`src/models/d4rt_inprocess.py`):
1. **Slim checkpoint**: a file `opend4rt_weights.pt` with the weights only (4.65 GB), created once.
2. **Memory mapping** (`torch.load(mmap=True)`): the file is not read in one go. The operating system maps it to virtual memory and loads a page only when it is accessed.
3. **`meta` device**: the model is built on a fake device where tensors have a shape but **no storage**. No random weights are allocated.
4. **`load_state_dict(assign=True)`**: the model's parameters **become** the loaded tensors instead of being copied into (no double copy).
5. **Non-persistent buffer**: the Fourier-feature frequencies (`query_embedder.uv_encoder.frequencies` $= 2^{k}\pi$) are not in the checkpoint and stayed on `meta`. They are recomputed, then we check that no `meta` tensor is left.
6. Move to GPU, eval mode, gradients off. Inference in **fp16 autocast** (validated by the gate).

Open-D4RT is loaded **in the same process** as our code, by appending its `src` folder to the path of our `src` package, with a check that no sub-package shares a name.

### 10.4 Encoder cache — **DONE** (full run to start after the download)

**Theory.** The encoder is **frozen**: its output only depends on the clip. While training the decoder, recomputing the encoder (about 1 billion parameters, 40 layers) at every epoch would be wasteful. It is run **once** per clip and its output is stored. Training then loads only the decoder and the cached memories: much less compute and GPU memory.

**Implementation** (`scripts/cache_d4rt_memory.py`):
- `encode_video` under fp16 autocast, aspect ratio = $W/H$ (1 for Kubric);
- output stored as `cache/d4rt_memory/<split>/<clip>.npy`, shape **(4,097, 1,280) in fp16, i.e. 10.5 MB per clip**, written atomically (temporary file then rename, so that a half-written file is never left);
- about 1 s per clip on the laptop's RTX 4060.

**Check** (`--check`): decoding queries from the cached memory, then through a full model pass: **0.0000 px difference and 0% flipped visibility**. The cache is exact (the memory is already fp16 under autocast).

### 10.5 LoRA — **DONE**

#### Theory

**The problem with full fine-tuning.** Fine-tuning the 1.16 billion parameters requires storing their gradients and the optimiser state (Adam: 2 values per parameter), i.e. several times the model size in memory. Impossible on Colab. And with little data, there is a risk of damaging what the model already knows.

**The LoRA idea** (Low-Rank Adaptation, Hu et al., 2021). Hypothesis: the useful **change** of a weight matrix during adaptation has a **low rank** (it lives in a small subspace). Instead of learning a full matrix $\Delta W$ of size $d_\text{out} \times d_\text{in}$, it is written as the product of two thin matrices:

$$W' = W + \frac{\alpha}{r}\,B\,A, \qquad B \in \mathbb{R}^{d_\text{out}\times r},\; A \in \mathbb{R}^{r\times d_\text{in}},\; r \ll \min(d_\text{in}, d_\text{out})$$

- $W$ stays **frozen**; only $A$ and $B$ are trained: $r(d_\text{in} + d_\text{out})$ parameters instead of $d_\text{in} d_\text{out}$. For $d = 1{,}280$ and $r = 8$: 20,480 instead of 1.6 million (80 times fewer).
- **Initialisation**: $A$ random (Kaiming), $B = 0$. So $BA = 0$ at the start: the model starts **exactly** as the original model, and training starts from a point that already works.
- **$\alpha / r$ factor**: keeps the update magnitude comparable when the rank changes (with $\alpha = r$, the factor is 1).
- After training, the update can be **merged**, $W' = W + \frac{\alpha}{r}BA$: no extra cost at inference.
- The optimiser state only covers $A$ and $B$. Activations must still be kept to backpropagate through the frozen layers.

#### Our implementation (`src/models/lora.py`)

**Technical problem.** The usual way to add LoRA is to wrap an `nn.Linear` layer (its `forward` adds $BAx$). But PyTorch's attention, `nn.MultiheadAttention`, **does not go through the `forward` of its sub-layers**: it reads its matrices `in_proj_weight` and `out_proj.weight` directly. A wrapper on `forward` would be bypassed.

**Solution: a parametrization** (`torch.nn.utils.parametrize`). A function is registered on **the weight itself**: every time the module reads `in_proj_weight`, PyTorch returns $W + \frac{\alpha}{r}BA$ instead of $W$. It works however the weight is read.

- **`LoRA(out, in, rank, alpha, groups)` class**: holds $A$ (shape `(groups, r, in)`, Kaiming init) and $B$ (shape `(groups, out/groups, r)`, zero init); `forward(W)` returns $W + \text{scale} \cdot \operatorname{concat}_g(B_g A_g)$.
- **`groups=3` for Q, K, V**: `in_proj_weight` stacks the three matrices $W_Q$, $W_K$, $W_V$ (shape $3d \times d$). A single LoRA on the stacked matrix would force Q, K and V to share the same $A$. With `groups=3`, each one gets its own factors $(A_g, B_g)$, as in the LoRA paper where $W_Q$ and $W_V$ are adapted separately.
- **`add_lora(module, name, ...)`**: freezes the weight and registers the parametrization.
- **`add_lora_to_d4rt_decoder(model, rank=8)`**: in each of the 8 decoder blocks, targets the Q/K/V projection of the cross-attention (`cross_attn.in_proj_weight`, groups=3), the output projection (`cross_attn.out_proj.weight`) and the two MLP layers (`ff[0]`, `ff[3]`).
- The `uv_2d` and `visibility` heads are small (3,843 parameters) and fully trained.
- **`trainable_state_dict()`**: saves only $A$, $B$ and the heads, i.e. files of a few MB.

**Numbers on the real decoder:**
- rank 8: **1.39 M** trainable parameters; rank 16: **2.79 M** (about 0.1% and 0.2% of the model);
- output identical to the original model at initialisation (difference 0.0);
- forward + backward pass on 1,024 queries: peak of **5.3 GB** GPU memory, of which about 4.7 GB is the frozen model (the encoder can be removed from the GPU during training, since its output is cached).

**Tests** (`tests/test_lora.py`, 4 CPU tests, all passing):
1. at initialisation, the output does not change;
2. a change of $A, B$ does reach the output of `nn.MultiheadAttention`;
3. the effective weight with `groups` is exactly $W + \text{scale}\cdot\operatorname{concat}(B_gA_g)$;
4. only $A$ and $B$ receive gradients.

### 10.6 AMP (mixed precision)

**Theory.** Automatic Mixed Precision runs the safe operations (matrix products, convolutions) in **fp16** (16 bits) and keeps the sensitive ones (sums, normalisations, losses) in fp32. Half the activation memory, and much faster on GPU tensor cores. During training, small gradients may become zero in fp16 (*underflow*): a **GradScaler** multiplies the loss by a large factor before backpropagation, then divides the gradients before the update.

**Done**: fp16 inference validated (AJ identical within 0.0002, 3 times faster). **AMP training: NOT DONE YET** (part of the training script).

### 10.7 Training — **NOT DONE YET**

### 10.8 `d4rt_lora` trackers in `scripts/evaluate.py` — **NOT DONE YET**

### 10.9 DAVIS evaluations and 3D check (Q13) — **NOT DONE YET**

### 10.10 Write-up of Q11–Q14 — **NOT DONE YET**

---

## 11. Technical problems and lessons

| Problem | Cause | Fix or workaround |
|---|---|---|
| The laptop crashes when loading D4RT | 14 GB checkpoint fully loaded into RAM, plus a copy of the model | Weights only (4.65 GB), mmap, `meta` device, `assign=True`, fp16 (section 10.3) |
| Very slow runs, then crashes | On Windows, when GPU memory is full the driver spills into system RAM ("shared GPU memory") instead of failing | Reduce memory (fp16, release references), watch RAM; big runs on Colab |
| CoTracker3 offline on full DAVIS videos | Does not fit in an 8 GB GPU | Run on Colab or a larger machine |
| Fourier frequencies left on `meta` | Non-persistent buffer, absent from the checkpoint | Explicit recomputation + "no meta tensor" check |
| Classic LoRA bypassed by attention | `nn.MultiheadAttention` reads its weights directly | Weight parametrization (section 10.5) |
| Inverted Kubric visibility | The release's `visibility` field is an occlusion flag | Checked on off-screen points; visible = not(occlusion) |
| Truncated Kubric downloads | Dropped connection during a 320 MB download | Size check and automatic retries |
| Files of `src/datasets/` not tracked by git | The `datasets/` pattern in `.gitignore` also matches them | `git add -f` for new files in that folder |
| `fcntl` on a branch | Module only available on Linux | To replace before merging |
| Wrong VGGT summary | `Papers/03_VGGT_Summary.md:129` gives AJ 55–65% for stock VGGT | To fix (the number comes from an unreleased model) |

**General lessons:**
- Check the evaluation framework with a `gt` tracker (everything must be 1.0) before trusting a number.
- Always compare with the ground truth before blaming a model (jitter, depth upper bound).
- Keep a clear line between paper facts and interpretation, and say how many sequences a conclusion rests on.

---

## 12. Open points

- **Open-D4RT / paper gap** on TAPVid-3D (DriveTrack 2.59% vs 25.70%): no bug found, cause unknown.
- (closed on 2026-12-21) **Juggle in 3D**: the low scores came from VGGT's predicted intrinsics.
- (closed on 2026-12-26) **Final 2D protocol**: full videos, first-visible queries.
- **Two VGGT 2D trackers**: `VGGTTracker2D` for Q6, chained 8-frame windows inside `vggt_3d` for Q10. Proposal: state it in the report.
- **Q1 for VGGT**: the "non-rigid" hypothesis is weakly supported (non-significant correlation); motion amplitude explains the failures better.
- (closed on 2026-12-29) **Missing rows**: the 2D and 3D tables and the Q5 and Q9 figures are complete.
- (closed on 2026-12-22) **Intrinsics**: dataset intrinsics by default, predicted intrinsics as an ablation.
- **TA answer** on the extension.
- (closed, #10) **Step 4**: training, evaluations and write-up are done.

---

## 13. Appendix: where to find what

| Topic | Files |
|---|---|
| Assignment | `steps.md`, `project_3_Tracking_AML2026.pdf` |
| Papers and summaries | `Papers/` (4 PDFs, one summary per paper, `PROJECT_SYNTHESIS_AND_QUESTIONS_MAP.md`) |
| Work plan and specs | `docs/README.md`, `docs/*_spec.md` |
| Loaders | `src/datasets/tapvid.py`, `tapvid3d.py` (`kubric.py` on `feat/extension`) |
| Interfaces and trackers | `src/tracking/` (`base.py`, `cotracker.py`, `lifting.py`, `gt_depth_lifting.py`, `vggt_3d.py`, `d4rt.py`) |
| 2D baselines | `src/models/baselines/` |
| Depth | `src/models/depth/` |
| Metrics | `src/evaluation/metrics.py` |
| Evaluation and tuning | `scripts/evaluate.py`, `scripts/tune.py` |
| Extension (branch `feat/extension`) | `docs/extension_spec.md`, `scripts/prepare_kubric.py`, `src/models/d4rt_inprocess.py`, `scripts/cache_d4rt_memory.py`, `src/models/lora.py`, `tests/test_lora.py` |
| 3D baselines (branch `feat/3d-tracking`) | `src/tracking/lifted.py`, `src/tracking/dino_cv_3d.py`, `results/3d/table.csv` |
| 2D results | `results/2d/` (CSV per tracker and subset, `tuning/`) |
| 3D results | `results/3d/`, `results/step1_analysis.md`, `results/depth_lifting_q7.md`, `results/d4rt_analysis.md` |
| Data (not tracked) | `data/tapvid_davis/`, `data/tapvid3d/`, `data/kubric/` |
| Caches (not tracked) | `cache/dinov3/`, `cache/depth/`, `cache/d4rt_memory/` |
| Open-D4RT (not tracked) | `third_party/Open-d4rt/` (checkpoint and `opend4rt_weights.pt` in `checkpoints/`) |
