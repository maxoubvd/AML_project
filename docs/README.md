# Work plan: branches and specs

Each branch starts from `main`, follows its spec, and merges back through a PR. Shared code (loaders, metrics, tracker interface) is already in `main`; see `eval_common_spec.md`.

The current order of work, step by step for each branch, is in [next_steps.md](next_steps.md).

For the VGGT 2D diagnostics and terminal recipes, see [vggt_2d_experiments.md](vggt_2d_experiments.md).

| Branch | Spec | Questions | Owner | Depends on |
|---|---|---|---|---|
| `feat/eval-common` (merged) | [eval_common_spec.md](eval_common_spec.md) | — | Mohammadreza | — |
| `exp/vggt_non_rigid` | [step1_subset_spec.md](step1_subset_spec.md), part A | Q1, Q2 | Paul | — |
| `feat/step1-d4rt` | [step1_subset_spec.md](step1_subset_spec.md), part B | Q1, Q2 | Mohammadreza | — |
| `feat/2d-baselines` (merged) | [2d_baselines_spec.md](2d_baselines_spec.md) | Q4 | Maxime | — |
| `feat/2d-baselines-eval` | [next_steps.md](next_steps.md) | Q4, Q6 | Maxime | `exp/vggt_non_rigid` (window file) |
| `feat/2d-models` | [2d_models_spec.md](2d_models_spec.md) | Q3, Q5, Q6 | Alexis (tentative) | `feat/2d-baselines` (for Q5/Q6 only) |
| `feat/qualitative-figures` | [2d_models_spec.md](2d_models_spec.md), Q5 section | Q5 | Maxime (figure script; Q5 was suggested for Alexis, to agree) | VGGT row: `exp/vggt_non_rigid` |
| `feat/depth-lifting` | [depth_lifting_spec.md](depth_lifting_spec.md) | Q7 | Alexis | — |
| `feat/3d-tracking` | [3d_tracking_spec.md](3d_tracking_spec.md) | Q8, Q9, Q10 | Mohammadreza (VGGT 3D), rest TBD | 2d-baselines, 2d-models, depth-lifting |
| `feat/extension` | [extension_spec.md](extension_spec.md) (proposal, to agree with the TA) | Q11–Q14 | Maxime | D4RT 2D score (`feat/2d-models`) |

## Rules for every branch

- Code goes in `src/`, experiments in `notebooks/<branch topic>/`. Nobody edits the root `notebook.ipynb` in parallel.
- Every result in a table comes from `scripts/evaluate.py`, so every row uses the same metric code.
- Merge `main` into your branch regularly. Keep PRs small enough to review.
- Datasets, weights and caches stay out of git (`data/`, `cache/`, `*.npz`, `*.pt`).
