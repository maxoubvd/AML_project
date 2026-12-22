# AML Project: 2D and 3D Point Tracking using VGGT and D4RT

> **Politecnico di Torino — Advanced Machine Learning (2026–2027)**  
> **Instructor:** Alessandro Marinai  
> **Student Workspace:** `/home/maxime/Desktop/PoliTo/S1/Advanced Machine Learning/Project/AML_project`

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

1. **[01_TAP-Vid_Summary.md](file:///home/maxime/Desktop/PoliTo/S1/Advanced%20Machine%20Learning/Project/AML_project/Papers/01_TAP-Vid_Summary.md)**:
   *Tracking Any Point in a Video* (Doersch et al., NeurIPS 2022).
   Covers 2D point tracking formulation, datasets (Kinetics, DAVIS, Kubric), and metrics ($AJ$, $< \delta_{avg}$, $OA$).

2. **[02_TAPVid-3D_Summary.md](file:///home/maxime/Desktop/PoliTo/S1/Advanced%20Machine%20Learning/Project/AML_project/Papers/02_TAPVid-3D_Summary.md)**:
   *Tracking Any Point in 3D* (Koppula et al., NeurIPS 2024).
   Covers 3D point tracking formulation, datasets (Aria Digital Twin, DriveTrack, Panoptic Studio), depth-adaptive thresholds ($\delta_{3D} = Z \cdot \delta_{2D} / f$), global median rescaling, and 3D metrics ($3D\text{-}AJ$, $APD_{3D}$, $OA$).

3. **[03_VGGT_Summary.md](file:///home/maxime/Desktop/PoliTo/S1/Advanced%20Machine%20Learning/Project/AML_project/Papers/03_VGGT_Summary.md)**:
   *Visual Geometry Grounded Transformer* (Wang et al., CVPR 2025).
   Covers Alternating-Attention transformer backbone, camera anchor coordinate frame ($g_1 = (I, 0)$), DPT heads, built-in CoTracker2 tracking head, and the static-scene assumption limitation.

4. **[04_D4RT_Summary.md](file:///home/maxime/Desktop/PoliTo/S1/Advanced%20Machine%20Learning/Project/AML_project/Papers/04_D4RT_Summary.md)**:
   *Efficiently Reconstructing Dynamic Scenes One D4RT at a Time* (Zhang et al., CVPR 2026).
   Covers universal pointwise querying $q = (u, v, t_{src}, t_{tgt}, t_{cam})$, unified 4D decoding (tracks, depth, point cloud, camera extrinsics/intrinsics), native dynamic scene tracking, and 2D adaptation.

5. **[PROJECT_SYNTHESIS_AND_QUESTIONS_MAP.md](file:///home/maxime/Desktop/PoliTo/S1/Advanced%20Machine%20Learning/Project/AML_project/Papers/PROJECT_SYNTHESIS_AND_QUESTIONS_MAP.md)**:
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

Trackers are registered in the `TRACKERS` dict of `scripts/evaluate.py`; adding one takes one line.

Use `--subset` with a subset text file to evaluate selected sequences. With `--subset`, the CSV is named `<tracker>_<subset>.csv`, so runs on different subsets do not overwrite each other.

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
