# Step 4 extension: fine-tuning the D4RT decoder for 2D tracking (Q11-Q14)

**In short.** We trained LoRA adapters on the decoder of Open-D4RT with a 2D tracking loss on synthetic Kubric clips, keeping the encoder frozen. On 25 real DAVIS videos, occlusion accuracy (OA) goes from 0.766 to 0.793 (rank 8). Position accuracy (APD) does not change (0.473 and 0.474), and the AJ change (0.309 to 0.315) is within the noise. Training the two output heads alone makes OA and AJ worse. The 3D scores drop slightly.

## Q11. Which problem does the extension address?

Open-D4RT tracks 2D points poorly. On `davis_no_tuning.txt` (25 videos) the stock model reaches AJ 0.309, below Lucas-Kanade (0.351), LK+DINOv3 (0.411) and CoTracker3 (0.607).

A possible reason, from the Open-D4RT code and config (not from an experiment): the 2D output is an auxiliary one. In the training config (`configs/train_effective.yaml`) the 2D and visibility losses have weight 0.1, against 1.0 for the 3D loss.

**Experimental question.** Is D4RT's 2D tracking limited by how the decoder reads the scene representation, which a small fine-tune can fix, or by what the frozen encoder stored, which it cannot fix?

We chose this direction after a first test on the 5 tuning videos, where stock D4RT had an OA of 0.942. We concluded then that the weakness was in position and not in occlusion. The 25 evaluation videos do not support the second half: OA is 0.766 there, against 0.873 for CoTracker3. Both parts of the output are weak.

## Q12. How is it implemented?

- **Frozen encoder, cached output.** The ViT-g encoder (about 1B parameters) runs once per training clip. Its output (4097 tokens of size 1280, fp16) is stored on disk, so training never loads the encoder.
- **Trained parameters.** Three variants, everything else frozen:

  | Variant | Trained | Parameters |
  |---|---|---:|
  | `heads` | the 2D position and visibility heads (two linear layers) | 3,843 |
  | `lora_r8` | the two heads + LoRA rank 8 on the attention and MLP weights of the 8 decoder blocks | 1,396,483 |
  | `lora_r16` | same, rank 16 | 2,789,123 |

  LoRA replaces a frozen weight W by W + s·BA, where B and A are thin matrices and only they are trained. B starts at zero, so training starts from the stock model. For inference the update is added into W, so the model keeps its size.
- **Data.** The Kubric release of CoTracker3, sequences 0-300: 855 training clips and 48 validation clips of 32 frames at 256x256, split by sequence. DAVIS and TAPVid-3D are never used in training or model selection.
- **Loss.** L1 on the 2D position plus binary cross-entropy on visibility, the two 2D terms of Open-D4RT's own loss, with the same 1:1 ratio. There is no 3D loss.
- **Optimisation.** AdamW, 4 clips x 512 queries per step, 1500 steps, warm-up then cosine decay, fp16 mixed precision (AMP). A run takes about 15 minutes and at most 2.7 GB of VRAM on an 8 GB laptop GPU, so it should fit on a Colab T4 (not tested there).
- **Two learning rates.** 1e-4 for the LoRA factors and 2e-6 for the heads. With 1e-4 on the heads, Kubric validation <δ_avg fell from 0.735 to 0.685 in 500 steps. Our explanation: the head maps 1280 features to 2 numbers, so one Adam step of that size can move a prediction by several pixels. The rates were chosen on Kubric validation.
- **Ablation on training length.** `lora_r8_long` is rank 8 trained for 5000 steps instead of 1500.

Code: `scripts/train_d4rt_lora.py`, `src/models/lora.py`, `src/models/d4rt_finetune.py`, `src/tracking/d4rt_lora.py`. All evaluations: `scripts/run_extension_eval.sh`.

## Q13. Results

### 2D tracking, DAVIS, 25 videos (`davis_no_tuning.txt`)

All rows come from `scripts/evaluate.py` with the same videos, queries and metric code.

| Method | AJ | APD | OA |
|---|---:|---:|---:|
| Static | 0.077 | 0.155 | 0.729 |
| DINOv3 + constant velocity | 0.291 | 0.433 | 0.799 |
| DINOv3 prototype | 0.309 | 0.449 | 0.767 |
| DINOv3 similarity | 0.312 | 0.453 | 0.763 |
| LK | 0.351 | 0.523 | 0.746 |
| LK + DINOv3 | 0.411 | 0.537 | 0.763 |
| CoTracker3 | **0.607** | **0.755** | **0.873** |
| D4RT stock | 0.309 | 0.473 | 0.766 |
| D4RT, heads only | 0.291 | 0.470 | 0.722 |
| D4RT, LoRA r8 | 0.315 | 0.474 | 0.793 |
| D4RT, LoRA r16 | 0.307 | 0.474 | 0.789 |
| D4RT, LoRA r8, 5000 steps | 0.305 | 0.465 | 0.806 |

Differences with the stock model, with 95% bootstrap intervals over the videos and the number of videos that get better / worse (`scripts/compare_runs.py`):

| Run | ΔAJ | ΔAPD | ΔOA |
|---|---|---|---|
| heads | **-0.018** [-0.031, -0.007], 7/18 | -0.002 [-0.008, +0.003], 10/14 | **-0.045** [-0.073, -0.021], 7/17 |
| LoRA r8 | +0.006 [-0.007, +0.022], 10/15 | +0.001 [-0.010, +0.012], 11/14 | **+0.027** [+0.013, +0.041], 19/6 |
| LoRA r16 | -0.002 [-0.013, +0.010], 10/15 | +0.001 [-0.010, +0.012], 11/14 | **+0.022** [+0.010, +0.036], 19/5 |
| LoRA r8, 5000 steps | -0.004 [-0.019, +0.013], 8/17 | -0.008 [-0.023, +0.008], 11/14 | **+0.040** [+0.018, +0.065], 19/6 |

Bold: the interval does not contain zero.

### 3D tracking, TAPVid-3D, 10 DriveTrack sequences of at most 32 frames

| Method | 3D-AJ | APD_3D | OA |
|---|---:|---:|---:|
| D4RT stock | **0.047** | **0.073** | 0.843 |
| D4RT, LoRA r8 | 0.042 | 0.066 | 0.849 |
| D4RT, LoRA r16 | 0.041 | 0.065 | 0.849 |

The 3D-AJ and APD_3D drops are small, but their intervals exclude zero for both ranks (LoRA r8 3D-AJ: -0.005 [-0.009, -0.002], better on 1 sequence, worse on 7, equal on 2). The OA changes are within the noise. This subset differs from the one of the Step 3 table, so these rows must not be mixed with it.

### Kubric validation (48 synthetic clips, used for model selection)

These scores come from the training script, not from `scripts/evaluate.py`, and are not comparable with the DAVIS table.

| Run | Best step | <δ_avg | EPE (px) | OA |
|---|---:|---:|---:|---:|
| stock | - | 0.735 | 3.50 | 0.953 |
| heads | 1250 | 0.741 | 3.43 | 0.953 |
| LoRA r8 | 1500 | 0.760 | 3.04 | 0.958 |
| LoRA r16 | 1500 | 0.760 | 3.03 | 0.959 |
| LoRA r8, 5000 steps | 5000 | 0.765 | 2.97 | 0.958 |

Full curves: `results/extension/train_*.csv`.

## Q14. Comments

### What the results show

1. **LoRA improves occlusion prediction on real videos.** All three LoRA runs raise OA, on 19 of 25 videos each. This is the only clear gain.
2. **Position accuracy does not improve on DAVIS.** On Kubric validation, LoRA reduces the position error by 13% (3.50 to 3.04 px). On DAVIS, APD stays at 0.473-0.474.
3. **The AJ gain of LoRA r8 is not reliable.** Its interval contains zero and 15 of 25 videos get worse. One video, drift-chicane (+0.130), accounts for most of it: without that video the mean change is +0.001.
4. **The heads alone are not enough.** Training them improves Kubric slightly but lowers OA and AJ on DAVIS. So the OA gain needs the change in the decoder blocks.
5. **More capacity or more steps do not fix position.** Rank 16 scores like rank 8. Training for 5000 steps helps a little on Kubric (+0.005 <δ_avg), but on DAVIS no difference with the 1500-step run is significant.
6. **There is a small cost in 3D.** The 3D head is frozen, but it reads decoder features that LoRA changed, and nothing in the loss protected them.

### Answer to the experimental question

The answer is split. For **visibility**, part of the limit was in the decoder: a small fine-tune recovers 2 to 4 points of OA, about a quarter of the gap to CoTracker3 for LoRA r8. For **position**, the decoder fine-tune does not help on real videos.

We planned to read "no gain" as evidence that the encoder output lacks fine 2D detail. The Kubric result makes that reading too strong, since the same fine-tune does improve position on synthetic clips. Our experiments cannot separate these explanations:

- **Domain gap:** the position gain is specific to Kubric images and motion.
- **Encoder limit:** the tokens lack the detail needed on real videos. D4RT also decodes each query in one pass, without the iterative correlation refinement of CoTracker3.
- **Clip mismatch:** training uses regularly spaced 32-frame clips. All 25 DAVIS videos are longer than that, so at test time a clip is the query frame plus the frames just before the target, often with a time gap that training never showed.

We also did not investigate why the heads-only run loses OA on DAVIS while it stays at 0.953 on Kubric. A visibility threshold that fits Kubric but not DAVIS is one possible cause.

### Limitations

- One seed per variant. The intervals cover the choice of videos, not the randomness of training.
- 25 videos with at most 25 points each; some videos have only 5.
- The 3D test is small (10 short driving sequences) and all its scores are very low, so the 3D cost is preliminary.
- Open-D4RT's training config already includes Kubric (weight 0.8 of 11.4), so our data is not new to the model. The fine-tune changes the weight of the 2D objective more than the data.
- Four variants were compared on the same 25 videos. We report all of them and do not pick a winner from DAVIS.
- All results concern Open-D4RT, a community re-implementation, and not the original D4RT.

### Possible next steps

In order of expected value: training clips built like the test clips (a distant query frame plus a contiguous window), which tests the clip mismatch; keeping the 3D loss during the fine-tune to protect the 3D output; a small local correlation module for position refinement.
