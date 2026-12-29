# Branch `feat/extension`: Step 4 extension (Q11–Q14)

**Owner:** Maxime · **Base:** `main` · **Merge:** PR into `main`
**Status:** done and merged (#10); results in `results/extension_analysis.md`. The TA has not answered the proposal yet. The assignment says the extension "should be discussed in advance with the TA", so nothing below is final until the team and the TA agree.

## Constraints from the assignment

- At least one component of VGGT or D4RT must be **trained or fine-tuned** to address a limitation we measured.
- It must run on Colab: train a small subset of parameters or a small module, with **LoRA**, **AMP** and **cached features**. No full fine-tuning.
- It answers one clearly defined experimental question about the two models.
- Q13: the new rows go into the existing table of the task, with the same metrics and the same evaluation setting, so they come from `scripts/evaluate.py`.

## Proposal A (recommended): LoRA on the D4RT decoder for 2D tracking

This is direction 2 of the assignment ("Improving D4RT for 2D point tracking").

### Problem (Q11)

D4RT is trained mainly for 3D. In the Open-D4RT training config (`third_party/Open-d4rt/configs/train_effective.yaml`) the 2D loss has weight 0.1 against 1.0 for the 3D loss, and about 63% of the sampling weight of the 9-dataset mixture goes to static scenes (TartanAir, ScanNet, BlendedMVS, Co3D, MVS-Synth; 7.2 out of 11.4). The checkpoint we use is named `OpenD4RT_32CLIP_9Dataset_NoAUG`, which matches this 9-dataset mixture, but we have not checked that it was trained with exactly this config. The 2D head (`uv_2d`) is therefore an auxiliary output. The D4RT paper also decodes every query in one feed-forward pass, without the iterative correlation refinement of CoTracker3 or TAPIR (see `Papers/04_D4RT_Summary.md`).

**Experimental question:** is D4RT's 2D tracking limited by how the decoder reads the scene representation, which a small fine-tune of the decoder can fix, or by what the frozen encoder has stored, which a decoder fine-tune cannot fix?

**Gate (measured 2026-12-16).** Stock Open-D4RT 2D (Alexis's `D4RTTracker2D` on `feat/2d-models`, native `uv_2d` head, fp16 autocast) on `davis_tuning.txt`, with `scripts/evaluate.py`: AJ 0.380, APD 0.483, OA 0.942. LK reaches AJ 0.465 on the same five sequences (best of its tuning grid), and CoTracker3 0.607 on `davis_no_tuning.txt`. D4RT has the best OA of all our trackers, so the gap is in localisation, not in occlusion. (Correction, 2026-12-17: this does not hold on the 25 evaluation videos, where stock D4RT has OA 0.766 against 0.873 for CoTracker3.) There is room to improve, so we go on with proposal A. Preliminary: five sequences.

### Why it fits the constraints

- Open-D4RT already separates `encode_video` (the 40-layer ViT-g encoder, about 1B parameters) from `decode_queries` (an 8-layer cross-attention decoder, hidden size 1280) in `src/model/d4rt.py`.
- **Caching:** for a 32-frame clip at 256×256, the encoder memory is about 16 × 16 × 16 = 4096 tokens of dimension 1280, so about 10 MB in fp16. 1,000 training clips take about 10 GB, which fits on Google Drive. The encoder then never runs during training.
- **LoRA + AMP:** LoRA adapters (rank 8–16) on the decoder's attention and MLP projections, plus the small `uv_2d` and `visibility` heads trained directly. A few million trainable parameters, on a T4.
- Open-D4RT already ships the training loss (`src/losses/d4rt_loss.py`) and the query sampler, so the 2D L1 loss and visibility BCE are reused, not rewritten.

### Implementation (Q12)

1. **Training data.** The Kubric release of CoTracker3 ([facebook/CoTracker3_Kubric](https://huggingface.co/datasets/facebook/CoTracker3_Kubric), Apache-2.0): about 5,870 sequences of 120 frames at 512×512, with 2D tracks and occlusion flags. **Never DAVIS, Kinetics or TAPVid-3D**, which are our evaluation sets. `scripts/prepare_kubric.py` streams sequences 0–300 (one archive is about 320 MB) and writes 32-frame clips at 256×256, one per frame stride 1, 2 and 3, with up to 1,024 tracks each (about 20 MB per sequence). Every 20th sequence goes to validation, so the split is by sequence. Gotcha: the archive field `NNNN_visibility.npy` is an **occlusion** flag. `src/datasets/kubric.py` reads the clips.
2. **Cache.** Run the frozen encoder once per training clip and store the memory tokens and the resized frames (the query embedding reads a 9×9 RGB patch around the query, so it needs the frames).
3. **Train.** Sample queries `(u, v, t_src, t_tgt, t_cam = t_tgt)` from the GT tracks, decode them against the cached memory, and train the LoRA adapters and the 2D/visibility heads with L1 on `uv_2d` and BCE on visibility. AMP, frozen encoder.
4. **Evaluate.** A new tracker class loads the LoRA weights on top of `D4RTTracker2D` and is registered as `d4rt_lora` in `TRACKERS["2d"]`. Its rows go into the Q6 table with the same windows and queries as every other row.

### Experiments (Q13)

| Row | What changes |
|---|---|
| `d4rt` | Stock Open-D4RT, native 2D head (baseline, from `feat/2d-models`) |
| `d4rt_heads` | Only the `uv_2d` and `visibility` heads are trained |
| `d4rt_lora_r8`, `d4rt_lora_r16` | LoRA on the decoder plus the heads |

Also report the 3D metrics of the fine-tuned model on our TAPVid-3D subset, to show whether the 2D gain costs 3D accuracy. Training with the 2D loss only, or with the 2D loss plus the original 3D loss, is a possible ablation if time allows.

How to read the result (Q14): if `d4rt_heads` already closes most of the gap, the 2D information is in the decoder output and only the readout was weak. If only LoRA on the decoder helps, the decoder's attention to the scene memory was the limit. If neither helps, the frozen encoder memory lacks the fine 2D detail, which supports the "no iterative local correlation" argument.

### Risks

- The D4RT 2D baseline is not measured yet (see above).
- The Open-D4RT encoder is large. Caching needs one pass of the full model per clip, so it should run on Colab or on a GPU with enough memory, once.
- Kubric is synthetic. A gain on Kubric that does not carry over to DAVIS is itself a result to report, but we should check the training loss and a held-out Kubric split before running DAVIS.

## Proposal B (alternative): fine-tune VGGT's tracking head on dynamic videos

Directions 1 and 3 of the assignment.

- **Problem.** The VGGT checkpoint we use was not trained for dynamic point tracking. The TAP-Vid numbers in the VGGT paper (Table 8, Section 4.6) come from CoTracker2 with a VGGT backbone fine-tuned on Kubric, which is not released. The stock tracking head scores AJ 0.30 against 0.75 for CoTracker3 on 20-frame DAVIS windows (Paul's runs). VGGT's 3D tracks are its 2D tracks lifted with depth, so a better 2D tracker would also improve the Step 3 VGGT row.
- **Implementation.** Freeze the aggregator, cache its output, and fine-tune the tracking head (or LoRA on it) on Kubric.
- **Why it is second.** The tracking head starts with a DPT feature extractor over 4 aggregator layers (2048-dimensional tokens, 1369 patches per frame at 518 px). Caching those is about 20 MB per frame in fp16, so about 100 times more than D4RT per clip. It would need fewer clips or a lower resolution. It also depends on Paul's shared VGGT tracker being merged.

## Progress

- [x] Gate: D4RT 2D score on `davis_tuning.txt` (see above). Proposal A chosen.
- [x] Proposal sent to the TA (2026-12-16), answer pending.
- [x] Kubric clips: `scripts/prepare_kubric.py`, `src/datasets/kubric.py`.
- [x] Encoder cache: `src/models/d4rt_inprocess.py` loads Open-D4RT in-process (weights-only file, `meta` device, memory-mapped weights), `scripts/cache_d4rt_memory.py` stores 4097 × 1280 fp16 tokens per clip (10.5 MB, about 1 s per clip on an 8 GB laptop GPU). Decoding from the cache matches a full forward pass exactly.
- [x] LoRA: `src/models/lora.py` (a weight parametrization, because `nn.MultiheadAttention` reads its weights directly), `tests/test_lora.py`. Rank 8: 1.39 M trainable parameters, rank 16: 2.79 M, plus 3,843 for the 2D and visibility heads. Zero output change at initialisation on the real decoder.
- [x] Training data complete: Kubric sequences 0–300, 855 training and 48 validation clips (5.6 GB), all cached.
- [x] Training script: `scripts/train_d4rt_lora.py` with `src/models/d4rt_finetune.py` (trained parameters, query sampling, 2D L1 + visibility BCE loss, checkpoint save/load), `tests/test_d4rt_finetune.py`. Encoder off the GPU: 2.7 GB peak VRAM, about 0.55 s per step (4 clips x 512 queries).
- [x] Learning rate. lr 1e-4 on the linear heads made them worse (Kubric val <delta_avg 0.735 -> 0.685 in 500 steps): one Adam step of that size on a 1280 -> 2 linear map moves the prediction by several pixels. The heads now have their own rate (`--head-lr` 2e-6); LoRA factors keep 1e-4. Chosen with 500-step pilots on the Kubric validation split only.
- [x] Three runs of 1500 steps (`checkpoints/d4rt_lora/`, logs in `results/extension/train_*.csv`). Best Kubric validation scores:

  | Run | <delta_avg | EPE (px) | OA |
  |---|---:|---:|---:|
  | stock | 0.735 | 3.50 | 0.953 |
  | heads | 0.741 | 3.43 | 0.953 |
  | LoRA r8 | 0.760 | 3.04 | 0.958 |
  | LoRA r16 | 0.760 | 3.03 | 0.959 |

- [x] Trackers registered in `scripts/evaluate.py` (`d4rt_stock`, `d4rt_heads`, `d4rt_lora_r8`, `d4rt_lora_r16`, ablation `d4rt_lora_r8_long`; 3D: stock, r8, r16). `d4rt_stock` reproduces the gate exactly (AJ 0.380 on `davis_tuning.txt`). `scripts/evaluate.py --resume` and `scripts/run_extension_eval.sh` let the long evaluations run in several sessions.
- [x] `d4rt_stock` on `davis_no_tuning.txt`: AJ 0.309, APD 0.472, OA 0.766 (LK 0.351, LK+DINO 0.411, CoTracker3 0.607).
- [x] 2D and 3D evaluations and the 5000-step LoRA r8 ablation. On `davis_no_tuning.txt`, LoRA r8 raises OA from 0.766 to 0.793 and leaves APD unchanged (0.473 and 0.474); AJ 0.309 -> 0.315 is within the noise. Heads only: OA drops to 0.722. 3D-AJ drops slightly (0.047 -> 0.042).
- [x] `scripts/compare_runs.py`: paired differences between two result files, with bootstrap intervals.
- [x] Write-up (Q11–Q14): `results/extension_analysis.md`.
