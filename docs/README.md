# Work plan: branches and specs

Each branch starts from `main`, follows its spec, and merges back through a PR. Shared code (loaders, metrics, tracker interface) is already in `main`; see `eval_common_spec.md`.

The decisions in force and the remaining work are in [next_steps.md](next_steps.md). Read it before starting or resuming a branch: some specs were written before those decisions.

For the VGGT 2D diagnostics and terminal recipes, see [vggt_2d_experiments.md](vggt_2d_experiments.md).

State on 2026-12-29:

| Branch | Spec | Questions | Owner | State |
|---|---|---|---|---|
| `feat/eval-common` | [eval_common_spec.md](eval_common_spec.md) | — | Mohammadreza | merged (#3) |
| `feat/step1-d4rt` | [step1_subset_spec.md](step1_subset_spec.md), part B | Q1, Q2 | Mohammadreza | merged (#5) |
| `exp/vggt_non_rigid` | [step1_subset_spec.md](step1_subset_spec.md), part A | Q1, Q2 | Paul | merged (#14) |
| `feat/2d-baselines`, `feat/2d-baselines-eval` | [2d_baselines_spec.md](2d_baselines_spec.md) | Q4 | Maxime | merged (#6, #9) |
| `feat/2d-models` | [2d_models_spec.md](2d_models_spec.md) | Q3 | Alexis | merged (#15), finished; Q3, Q5 and Q6 written up in [step2_analysis.md](../results/step2_analysis.md) |
| `feat/qualitative-figures` | [2d_models_spec.md](2d_models_spec.md), Q5 section | Q5 | Maxime | merged (#12); figure complete with the 8 methods |
| `feat/depth-lifting` | [depth_lifting_spec.md](depth_lifting_spec.md) | Q7 | Mohammadreza | merged (#8) |
| `feat/3d-tracking` | [3d_tracking_spec.md](3d_tracking_spec.md) | Q8, Q9, Q10 | Mohammadreza | merged (#16); Q7 to Q10 written up in [step3_analysis.md](../results/step3_analysis.md) |
| `feat/extension` | [extension_spec.md](extension_spec.md) | Q11–Q14 | Maxime | merged (#10); answer of the TA pending |

## Rules for every branch

- Code goes in `src/`, experiments in `notebooks/<branch topic>/`. Nobody edits the root `notebook.ipynb` in parallel.
- Every result in a table comes from `scripts/evaluate.py`, so every row uses the same metric code.
- Merge `main` into your branch regularly. Keep PRs small enough to review.
- Datasets, weights and caches stay out of git (`data/`, `cache/`, `*.npz`, `*.pt`).
