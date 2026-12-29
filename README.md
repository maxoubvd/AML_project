# AML Project: 2D and 3D Point Tracking using VGGT and D4RT

> **Politecnico di Torino — Advanced Machine Learning (2026–2027)**  
> **Instructor:** Alessandro Marinai

---

## 📌 Project Overview
The objective of this project is to study, benchmark, and adapt two foundation vision models for point tracking in video sequences:
- **VGGT (Visual Geometry Grounded Transformer)**: Designed for multi-view geometry and 2D point tracking on static scenes.
- **D4RT (Dynamic 4D Reconstruction & Tracking)**: Designed for feedforward dynamic 3D scene reconstruction and 3D point tracking.

Evaluation is performed on two complementary benchmarks:
- **TAP-Vid** (2D Point Tracking benchmark)
- **TAPVid-3D** (3D Point Tracking benchmark)

---

## 📚 Paper Summaries & Analysis Documents

Each reference paper has a dedicated markdown document detailing its technical formulation, architecture, evaluation metrics, critical flaws, connections to the project questions (Q1–Q14), and oral exam prep:

1. **[01_TAP-Vid_Summary.md](Papers/01_TAP-Vid_Summary.md)**:
   *Tracking Any Point in a Video* (Doersch et al., NeurIPS 2022).
   Covers 2D point tracking formulation, datasets (Kinetics, DAVIS, Kubric), and metrics ($AJ$, $< \delta_{avg}$, $OA$).

2. **[02_TAPVid-3D_Summary.md](Papers/02_TAPVid-3D_Summary.md)**:
   *Tracking Any Point in 3D* (Koppula et al., NeurIPS 2024).
   Covers 3D point tracking formulation, datasets (Aria Digital Twin, DriveTrack, Panoptic Studio), depth-adaptive thresholds ($\delta_{3D} = Z \cdot \delta_{2D} / f$), global median rescaling, and 3D metrics ($3D\text{-}AJ$, $APD_{3D}$, $OA$).

3. **[03_VGGT_Summary.md](Papers/03_VGGT_Summary.md)**:
   *Visual Geometry Grounded Transformer* (Wang et al., CVPR 2025).
   Covers Alternating-Attention transformer backbone, camera anchor coordinate frame ($g_1 = (I, 0)$), DPT heads, built-in CoTracker2 tracking head, and the static-scene assumption limitation.

4. **[04_D4RT_Summary.md](Papers/04_D4RT_Summary.md)**:
   *Efficiently Reconstructing Dynamic Scenes One D4RT at a Time* (Zhang et al., CVPR 2026).
   Covers universal pointwise querying $q = (u, v, t_{src}, t_{tgt}, t_{cam})$, unified 4D decoding (tracks, depth, point cloud, camera extrinsics/intrinsics), native dynamic scene tracking, and 2D adaptation.

5. **[PROJECT_SYNTHESIS_AND_QUESTIONS_MAP.md](Papers/PROJECT_SYNTHESIS_AND_QUESTIONS_MAP.md)**:
   Cross-paper comparative analysis, architectural comparison matrix, and a direct mapping to **all project questions (Q1 to Q14)** across Steps 1 to 4.

---

## 🛠️ Project Steps Breakdown

- **Step 1: Subset Selection from the 2 Benchmarks**
  - Identify concrete flaws in VGGT (static scene bias on dynamic/non-rigid objects) and D4RT (sub-pixel 2D jitter / patch lookup sensitivity under occlusion).
  - Justify subset selection and document with 3 qualitative examples and metrics (Q1, Q2).
- **Step 2: 2D Point Tracking**
  - Produce 2D tracks with VGGT (native CoTracker2 head) and D4RT (auxiliary 2D head or 3D perspective projection) (Q3).
  - Implement 6 mandatory 2D baselines: Lucas–Kanade, DINOv3 similarity, DINOv3 prototype, LK+DINOv3, DINOv3+Constant Velocity, CoTracker3 (Q4).
  - Visual qualitative predictions (Q5) and benchmark results table ($AJ$, $< \delta_{avg}$, $OA$) (Q6).
- **Step 3: 3D Point Tracking**
  - Adapt VGGT to 3D tracking (unprojecting 2D tracks via VGGT depth/poses or external Depth Anything 3) (Q7).
  - Native 3D tracking with D4RT.
  - Implement 5 mandatory 3D baselines with depth and camera poses (Q8).
  - Visual qualitative 3D trajectories (Q9) and benchmark results table ($3D\text{-}AJ$, $APD_{3D}$, $OA$) under Global Median Rescaling (Q10).
- **Step 4: Extension (Training-based on Colab)**
  - Choose one direction: Improving VGGT for 3D tracking, improving D4RT for 2D tracking, or a novel motivated idea (Q11).
  - Lightweight training strategy: LoRA, AMP (FP16), feature caching (Q12).
  - Benchmark comparison table (Q13) and discussion of results (Q14).

---

## ⚙️ Environment Setup

Requires **Python 3.12** (3.10+ should also work). `requirements.txt` targets **PyTorch built for CUDA 12.6**, so a GPU run needs an NVIDIA GPU and driver. Without one, PyTorch still imports but runs on CPU only.

### 1. Create the virtual environment

| OS | Command |
| :--- | :--- |
| **Linux** | `python3 -m venv .venv` |
| **macOS** | `python3 -m venv .venv` |
| **Windows** (PowerShell / cmd) | `py -3.12 -m venv .venv` |

### 2. Activate it

| OS / shell | Command |
| :--- | :--- |
| **Linux / macOS** (bash, zsh) | `source .venv/bin/activate` |
| **Linux / macOS** (fish) | `source .venv/bin/activate.fish` |
| **Windows** (PowerShell) | `.venv\Scripts\Activate.ps1` |
| **Windows** (cmd) | `.venv\Scripts\activate.bat` |

> On Windows PowerShell, if activation is blocked, run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Deactivate at any time with `deactivate`.

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **macOS:** CUDA is not available. Remove the `--extra-index-url` line from `requirements.txt` before installing; PyTorch will use CPU (or Apple `mps`).
> **Google Colab:** `torch` and `torchvision` are preinstalled with CUDA. Remove those two lines from `requirements.txt` before installing.

### 4. Check the installation

```bash
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
```

### Optional: faster setup with `uv`

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt   # works on Linux, macOS and Windows
```

### 5. Third-party code (not on PyPI)

Install from source, as listed at the bottom of `requirements.txt`:

```bash
pip install git+https://github.com/facebookresearch/vggt
git clone https://github.com/Lijiaxin0111/Open-d4rt third_party/Open-d4rt
pip install git+https://github.com/google-deepmind/tapnet
```

`third_party/`, `.venv/`, datasets, checkpoints and cached features are git-ignored.

---

## ▶️ TAP-Vid DAVIS scripts (VGGT vs CoTracker3)

The scripts in `scripts/` expect the TAP-Vid DAVIS pickle at `data/tapvid_davis/tapvid_davis/tapvid_davis.pkl` (download it from the [TAP-Vid repository](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md)) and must be run from the repository root. They select `cuda`, then `mps`, then `cpu`.

| Script | Purpose |
| :--- | :--- |
| `scripts/inspect_tapvid.py` | Print the dataset structure (videos, fields, shapes) |
| `scripts/preview_davis.py` | Plot the ground-truth query points on `breakdance` frames |
| `scripts/test_cotracker_davis.py` | Run CoTracker3 on `breakdance`, save predictions to `results/davis/breakdance/` |
| `scripts/test_vggt_davis.py` | Run the VGGT tracking head on the first 18 frames of `breakdance`, save predictions to the same folder |
| `scripts/analyze_visibility.py` | Compare predicted and ground-truth visibility (needs the CoTracker3 outputs) |
| `scripts/visualize_point_failure.py` | Render the failure of query point 4 (needs the CoTracker3 outputs) |
| `scripts/test_chair.py` | VGGT depth on `images/chair/`, writes `results/depth_maps_chair.png` |

Run order: `test_cotracker_davis.py` and `test_vggt_davis.py` first, since they produce the `.npy` files (git-ignored) that `analyze_visibility.py`, `visualize_point_failure.py` and `notebooks/03_vggt/02_vggt_vs_cotracker.ipynb` read.

---

## 🔗 Official Code Repositories
- **TAP-Vid:** https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md
- **TAP-Vid 3D:** https://tapvid3d.github.io/
- **VGGT:** https://github.com/facebookresearch/vggt
- **OpenD4RT:** https://github.com/Lijiaxin0111/Open-d4rt
## Shared Evaluation Framework

The shared evaluation framework provides common dataset loaders, tracker interfaces and official evaluation metrics for Q6, Q10 and Q13.

### Dependencies

Install the additional evaluation dependencies:

```bash
python -m pip install -r requirements-eval.txt
```

The evaluation environment was tested with Python 3.11.

### Dataset Paths

- TAP-Vid DAVIS: `data/tapvid_davis/tapvid_davis/tapvid_davis.pkl`
- TAPVid-3D: `data/tapvid3d/`

The 3D loader supports the ADT, PStudio and DriveTrack data formats.

### Running Evaluation

Run all commands from the repository root.

**2D evaluation:**

```bash
python -m scripts.evaluate --task 2d --data data/tapvid_davis/tapvid_davis/tapvid_davis.pkl --tracker cotracker3
```

**3D evaluation:**

```bash
python -m scripts.evaluate --task 3d --data data/tapvid3d --tracker gt
```

Available trackers:

- `gt`: Ground-truth sanity check.
- `static`: Static baseline.
- `cotracker3`: CoTracker3 offline baseline (2D only).
- `lk`, `dino_sim`, `dino_proto`, `lk_dino`, `dino_cv`: the mandatory 2D baselines (see below).
- `vggt`: stock VGGT tracking head (2D, see "VGGT code and weights" below).
- `d4rt`: stock Open-D4RT, native 2D head or 3D output. It loads the full 14 GB checkpoint in RAM.
- `d4rt_stock`: the same model from a weights-only file, for machines with 16 GB of RAM. Same 2D scores as `d4rt` on the tuning videos.
- `d4rt_dataset_k` (3D): D4RT's own 2D output and depth, lifted with the dataset intrinsics like the "+ depth" baselines.
- `d4rt_heads`, `d4rt_lora_r8`, `d4rt_lora_r16`, `d4rt_lora_r8_long`: Step 4 models. They need the checkpoints of `scripts/train_d4rt_lora.py`, which are not in git.
- `vggt_gt2d`, `depth_anything_gt2d`, `vggt_3d`: 3D lifting (Step 3).

Trackers are registered in the `TRACKERS` dict of `scripts/evaluate.py`; adding one takes one line.

Use `--subset` with a subset text file to evaluate selected sequences. With `--subset`, the CSV is named `<tracker>_<subset>.csv`, so runs on different subsets do not overwrite each other.

`--resume` saves each sequence as soon as it is scored and skips it on the next run. Delete the `.partial.csv` file after changing a tracker's settings.

### Evaluation Protocol

- TAP-Vid DAVIS: query-first protocol (first visible frame of each GT track).
- TAPVid-3D: the official queries stored in each file (`queries_xyt`). Files without them fall back to query-first, with a printed warning.
- 2D coordinates rescaled to 256 × 256 for evaluation.
- 3D trajectories expressed in per-frame camera coordinates.
- Official median scaling for 3D evaluation.
- 2D metrics: AJ, APD (average points within threshold), OA.
- 3D metrics: 3D-AJ, APD_3D, OA.

Per-sequence scores and their mean are saved in `results/<task>/<tracker>.csv`.

### Resumable VGGT 3D evaluation

`vggt_3d` checkpoints each completed official query-time group under
`results/checkpoints/vggt_3d/<sequence>/`. The group archive is written
atomically. On restart, completed groups are loaded and skipped; the manifest
rejects changed video/query data, cached VGGT geometry, model revision/weights,
or tracking settings. Keep the checkpoint directory to resume, and use the
same `--checkpoint-dir` value for every run. A Ctrl+C during a group leaves
that unfinished group to be computed again; all previously completed groups
remain reusable. Depth estimation is not part of this evaluation command.

The canonical `juggle_5` sequence has a dedicated subset file. From the
repository root, start or resume its evaluation with:

```bash
python -m scripts.evaluate --task 3d --tracker vggt_3d --data data/tapvid3d --subset configs/subsets/vggt_juggle_5.txt --checkpoint-dir results/checkpoints/vggt_3d_juggle_5
```

Progress reports completed query groups, elapsed time, and an estimated
remaining time. Evaluation metrics are written when the sequence finishes.

### Validation

- Ground-truth sanity checks: all metrics equal to 1.0.
- Static baselines: successfully tested in 2D and 3D.
- CoTracker3: evaluated on all 30 DAVIS sequences.
- ADT, PStudio and DriveTrack: loader compatibility tested.

CoTracker3 DAVIS results:

| AJ | APD | OA |
|---:|---:|---:|
| 62.56% | 76.88% | 88.17% |

### Current Limitations

ADT and PStudio tests used local WorldTrack release samples whose official benchmark split membership has not been verified. DriveTrack was tested using one official minival sequence.

The 3D static baseline assumes unit depth.

The dependency versions were tested in the existing environment but have not yet been validated through a fresh installation.
---

## 2D baselines (Step 2, Q4)

The five mandatory non-learned baselines live in `src/models/baselines/` and implement `Tracker2D`. Each class docstring explains how the method works.

| Tracker | Class | Method |
| :--- | :--- | :--- |
| `lk` | `LKTracker` | Pyramidal Lucas-Kanade (OpenCV), frame-to-frame chaining; visibility from the forward-backward error |
| `dino_sim` | `DinoSimilarityTracker` | Global cosine-similarity search of the query's DINOv3 feature in every frame, soft-argmax refinement |
| `dino_proto` | `DinoPrototypeTracker` | Same search with a prototype updated by EMA on confident matches (our definition of "prototype") |
| `lk_dino` | `LKDinoTracker` | LK step, checked with DINOv3 similarity; local DINOv3 re-localisation when LK fails |
| `dino_cv` | `DinoConstantVelocityTracker` | Constant-velocity prediction, local DINOv3 search around it |

**DINOv3:** `facebook/dinov3-vits16-pretrain-lvd1689m` (gated: accept the license on Hugging Face, then `hf auth login`). Frames are resized to multiples of 16 (DAVIS: 480×848, a 30×53 patch grid). The L2-normalised last-layer patch features are cached per video in `cache/dinov3/` (git-ignored) and shared by the four DINOv3 baselines.

**Tuning:** hyper-parameters were chosen by grid search on AJ over `configs/subsets/davis_tuning.txt` (camel, cows, horsejump-high, bike-packing, india) with `python -m scripts.tune --tracker <name> --data <davis.pkl>`. **These five sequences must not be part of any evaluation subset.** `configs/subsets/davis_no_tuning.txt` lists the 25 other DAVIS sequences.

**VGGT code and weights (2D adapter):** The adapter first honors an explicit checkout (`VGGTTracker2D(vggt_root=...)` or `VGGT_ROOT`), otherwise imports `vggt` from the model's Python environment, then tries a checkout at `AML_project/vggt/`. Use the checkout root containing `vggt/models/vggt.py`, not the inner package directory. The optional package install is listed in `requirements.txt`. The adapter never downloads code.

Weights are resolved separately: constructor `checkpoint=...`, then `VGGT_CHECKPOINT`, then `<torch.hub.get_dir()>/checkpoints/model.pt` (normally `~/.cache/torch/hub/checkpoints/model.pt`), then `facebook/VGGT-1B` on Hugging Face (downloaded once, the same file as the VGGT depth code). Weights are loaded only on first inference. With the existing sibling checkout, run this from `AML_project/` before batch or tuning commands:

```bash
export VGGT_ROOT="$(cd ../vggt && pwd)"    # unnecessary when VGGT is installed
# export VGGT_CHECKPOINT=/absolute/path/to/model.pt  # only for non-default weights
```

`--model-python` chooses the worker interpreter; it does not select a checkout. When switching between VGGT implementations, start a fresh model process and use a fresh batch output directory rather than resuming old predictions.

**VGGT inference windows:** The registered tracker and visibility tuner use `window_size=20` total frames per model call. The window-size study did not identify a clear optimum; 20 was chosen as the largest size Paul can run reliably on his GPU, not as an accuracy optimum. For each query-time group, the original query frame and its original coordinates anchor every block; up to 19 consecutive new target frames follow. Target blocks do not overlap and the last is not padded. A suffix that fits is passed unchanged. After a block boundary the model does not see intervening frames from the previous block; this is not full-context tracking. This setting does **not** change the DAVIS evaluation clips, queries, or metrics.

For legacy full-suffix inference, construct `VGGTTracker2D(window_size=None)` or pass `--vggt-window-size full` to `scripts.pilot_2d` / `scripts.batch_2d`. Use an integer ≥2 to override the default (e.g. `--vggt-window-size 8` to exercise multiple blocks on a 20-frame clip). New prediction bundles and batch receipts record `window_size`; old VGGT receipts have no such field and can only be resumed with `full`. Use a new output directory when changing this setting.

**Backward tracking and raw outputs:** DAVIS defaults to forward-only. For official mid-video 3D queries, use `tracker = VGGTTracker2D(bidirectional=True)`. Its `track(video, queries)` returns source-pixel positions and Boolean visibility in chronological order, also for frames before the query. Reverse blocks start at the same original anchor; predictions never seed another block. Use `tracks, vis, conf = tracker.track_raw(video, queries)` instead to get both scores from the same model calls. Untested pre-query scores in forward-only mode are NaN; an isolated known query with no target has unit anchor scores.

**Reproduce or inspect the historical DAVIS window batch** (diagnostic, not the held-out Q6 table). Run from the repository root with the worker environment configured above. `EVAL=data/pilot_eval_env/bin/python` in the examples below. Choose new paths when freezing selections or writing new predictions.

```bash
# Preview the exact sampling policy; append --freeze-dir data/selections/NEW to freeze.
"$EVAL" -m scripts.plan_davis_windows --frame-length 20 --overlap 5 --query-points first-visible
# Single-clip input and GT sanity check; pilot_2d also supplies the isolated worker used by batch_2d.
"$EVAL" -m scripts.pilot_2d --selection data/selections/my_selection/clip_000.npz --check-only
# Historical five-job protocol; --dry-run verifies existing files, without new inference.
"$EVAL" -m scripts.batch_2d --clips data/selections/my_selection --output results/my_batch --vggt-window-size full --vggt-visibility-rule vis --vggt-visibility-threshold 0.5 --cotracker-modes matched standard-offline suffix-all whole-group --dry-run
# List clip keys / scores, then verify a selected pair against its source frames.
"$EVAL" -c 'from scripts.review_runs import inventory; print(inventory("results/my_batch")[:2])'
"$EVAL" -m scripts.pilot_review results/my_batch --clip clip_000-c1bc040453e9694f --mode matched
# pilot_player.html is the template loaded by pilot_review.player_html in the notebook, not a standalone CLI.
jupyter notebook notebooks/vggt_exploration/pilot_comparison.ipynb
```

The historical scores export belongs at `results/2d/vggt_vs_cotracker3_davis_windows.csv`. `results/` is ignored; publish selected deliverables explicitly, not the raw model runs. The local `batch_2d.py` queue uses a POSIX `fcntl` file lock; use Linux/Colab (or the shared evaluator CLI instead of this queue on Windows).

**Shared input protocol for the VGGT Step 1A comparison:** [`configs/windows/davis_full_video_frame0_proposal.json`](configs/windows/davis_full_video_frame0_proposal.json) specifies one full clip per DAVIS video (source frame 0, actual length, stride 1). The query policy uses only annotated points visible at frame 0; later GT visibility is unchanged. For the held-out comparison, pass `--windows configs/windows/davis_full_video_frame0_proposal.json --subset configs/subsets/davis_no_tuning.txt` to `scripts.evaluate --task 2d`. This is the frame-0 protocol for this PR, not the standard first-visible full-DAVIS baseline. All manifest queries were checked against VGGT's crop; the wrapper raises on a query outside the crop rather than discarding it. See [the findings and terminal commands](docs/vggt_step1_findings.md).

**VGGT visibility:** The frozen default is `visibility_rule="vis_times_conf", visibility_threshold=0.1`: `vis * conf > 0.1`. At `w=20` this had the highest mean AJ on the five DAVIS tuning videos (**14.2098%**, versus **14.1991%** for `vis > 0.5`; APD was **21.7234%** for both). The small AJ gain is a selection result, not evidence of a meaningful improvement. Historical runs used `vis > 0.5`; use the explicit overrides above to verify or reproduce them. Do not mix visibility settings in one run directory.

To reproduce tuning, compare `vis > τ` and `vis * conf > τ` at `τ = 0.1, 0.2, …, 0.9` from the project root:

```bash
data/pilot_eval_env/bin/python -m scripts.tune --tracker vggt \
  --data data/tapvid_davis/tapvid_davis/tapvid_davis.pkl \
  --model-python ../vggt/venv/bin/python
```

Use `--vggt-window-size W` for a different `w`. The model worker stores raw tracks, vis and conf in `results/2d/tuning/vggt_raw_w<W>/` (or `--raw-cache PATH`) with input/output hashes and model provenance. To score that same cache without GPU inference, repeat the command with `--reuse-raw`; optionally pass `--thresholds 0.3 0.5 0.7`. The cache will not be overwritten. `results/2d/tuning/vggt_grid.csv` is ranked by mean per-video AJ. Exact ties prefer `vis`, then the threshold closest to 0.5. The tuner reports the ranking without changing the frozen class defaults.

| Tracker | Hyper-parameters |
| :--- | :--- |
| `lk` | window 21 px, 3 pyramid levels, forward-backward threshold 2 px |
| `dino_sim` | visibility threshold 0.85, soft-argmax temperature 0.01 |
| `dino_proto` | visibility threshold 0.85, update threshold 0.95, EMA momentum 0.02, neighbourhood 0 |
| `lk_dino` | similarity threshold 0.85, search radius 5 patches, temperature 0.01, LK as above |
| `dino_cv` | visibility threshold 0.75, search radius 6 patches, temperature 0.01 |

For reference, over 14 DAVIS sequences the cosine similarity of the best match has a median of 0.91 for visible points and 0.81 for occluded ones. This statistic was only used to set the range of the threshold grids (0.7–0.9); the values themselves were selected on the tuning subset.

## 3D depth-lifted baselines (Step 3, Q8)

The five 2D-tracker-plus-depth baselines are registered as `lk_depth`,
`dino_sim_depth`, `dino_cv_3d`, `lk_dino_depth`, and `cotracker3_depth`.
They share cached VGGT depth and camera poses under
`cache/depth/vggt/<sequence>.npz`, and lift with the dataset intrinsics
(`intrinsics_source="dataset"`, as the TAPVid-3D baselines do; VGGT's own
intrinsics are an ablation, see `results/3d/intrinsics_diagnosis.md`). The four `Lifted3D` methods reuse their
existing 2D trackers and lift each frame independently into that frame's camera
coordinates. Official queries at nonzero frame times are tracked forward and
backward. `dino_cv_3d` instead predicts constant velocity in world coordinates,
projects that prediction into the target camera for local DINOv3 matching, and
returns the matched/lifted points in per-frame camera coordinates.

- **LK + VGGT depth:** LK supplies 2D pixel tracks; VGGT depth and the dataset intrinsics back-project each point to camera coordinates with the pinhole equations. The pose cache is not needed for this lifting, so no camera-to-world transformation affects the evaluator output; use `cam_to_world` only when converting the resulting per-frame points to world coordinates for Q9.
- **DINOv3 similarity + VGGT depth:** DINOv3 similarity supplies the 2D tracks, which are back-projected with the same VGGT depth and dataset intrinsics. As with LK, the tracker returns camera-frame coordinates directly; camera poses are used only to express those coordinates in a shared world frame for visualization.
- **DINOv3 + VGGT depth + 3D constant velocity:** The query is lifted in its query camera and transformed to world coordinates with that frame's `cam_to_world`. The world-space velocity prediction is transformed into the target camera and projected with its intrinsics to centre DINOv3 matching. A matched point is lifted back into target-camera coordinates and transformed to world coordinates for the velocity update; evaluator outputs stay in each frame's camera coordinates.
- **LK + DINOv3 + VGGT depth:** The combined LK/DINOv3 tracker produces 2D tracks, which use the shared VGGT depth and the dataset intrinsics for camera-frame lifting. Camera poses do not alter this evaluator output; `cam_to_world` supplies the common frame when plotting trajectories.
- **CoTracker3 + VGGT depth:** CoTracker3 produces 2D tracks forward and backward from the official queries, and the wrapper lifts them with the same cached VGGT depth and the dataset intrinsics. The result remains in per-frame camera coordinates; apply the cached camera-to-world pose only for a world-frame Q9 plot.

For Q9, `scripts/make_3d_trajectories.py` saves evaluator-compatible camera
tracks and their raw world-frame transforms, then plots the same selected
official queries for every method. The figure applies the official TAPVid-3D
global median scale to each method's predictions in camera coordinates before
transforming them; GT and raw prediction archives remain unscaled. Juggle has no
camera extrinsics in its source archive, so cached VGGT `cam_to_world` poses
provide an estimated common frame (anchored at frame 0), not ground-truth world
poses. CoTracker3 is forced to CPU. The official `juggle_5` queries include
five y-coordinates outside the 360-pixel image; they are preserved unchanged
for tracking and evaluation.

Run all five Q8 baselines and create the Q9 figure:

```bash
python -m scripts.make_3d_trajectories --sequence juggle_5
```

The script validates and reuses matching archives under
`results/3d/q9/juggle_5/`. To rebuild only the figure from those archives:

```bash
python -m scripts.make_3d_trajectories --sequence juggle_5 --plot-only
```

The Q10 table is assembled from existing metrics (missing method/sequence
results are marked `pending`) with:

```bash
python -m scripts.make_3d_table
```

Estimate any missing VGGT cache before evaluating; the evaluation wrapper will
also create it on first use:

```bash
python -m scripts.evaluate --task 3d --tracker lk_depth --data data/tapvid3d --subset configs/subsets/tapvid3d_test.txt
```
