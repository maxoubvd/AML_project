# Step 2 – 2D point tracking (Q3, Q5 and Q6)

All scores come from `scripts/evaluate.py`, which wraps the official TAP-Vid metric code. Q4 (the baselines) is answered in the class docstrings of [`src/models/baselines/`](../src/models/baselines/) and in the [README](../README.md).

## Q3: How VGGT and D4RT produce 2D tracks

Both models sit behind the same interface: `track(video, queries)` takes queries `(t, x, y)` in pixels and returns one position and one visibility flag per frame and per point. Both are used with their released weights, without any training on our side.

| | VGGT ([`vggt.py`](../src/tracking/vggt.py)) | D4RT ([`d4rt.py`](../src/tracking/d4rt.py)) |
|---|---|---|
| 2D output | built-in tracking head | native 2D output of the query decoder (`uv_2d`) |
| Weights | `facebook/VGGT-1B` | Open-D4RT, 32-frame checkpoint |
| Input size | width 518, aspect ratio kept (height cropped to 518 if larger) | 256×256, plus the original aspect ratio as a token |
| Frames per call | 20, including the query frame | 32, including the query frame |
| Visible when | `vis × conf > 0.1` | `sigmoid(visibility) > 0.5` |

### VGGT

**Model.** The backbone turns the frames into tokens, and a DPT head turns the tokens into dense tracking features at half the input resolution. The tracking head samples the feature of the query point, correlates it with the features of every frame and refines the positions over 4 iterations, in the style of CoTracker2. It returns a position, a visibility score and a confidence score per frame. We use this 2D output directly; depth and camera poses are not involved.

**Our adaptation to long videos.** A full DAVIS video (up to 100 frames) does not fit in 8 GB of GPU memory.

1. Points are grouped by query frame, and each group is tracked from that frame on.
2. The remaining frames are cut into blocks of 19. Every call receives the **original query frame first**, then one block.
3. The query is therefore always the annotated point. No prediction is passed from one block to the next, so errors do not accumulate across blocks.

The cost is that blocks do not communicate: the head has no motion history at the start of a block, and the gap between the query frame and the block grows along the video.

**Visibility.** The rule and the threshold were chosen on the five tuning videos, which are excluded from every table here.

### D4RT

**Model.** An encoder turns a clip into one global representation. A decoder then answers independent queries `(u, v, t_src, t_tgt, t_cam)`: where is the point seen at `(u, v)` in frame `t_src`, at time `t_tgt`, in the camera of `t_cam`? Besides the 3D position, the decoder predicts the 2D position in the target frame and a visibility score.

**Our adaptation.** We ask one query per point and per target frame, with `t_cam = t_tgt`, and read the 2D output. Coordinates are normalised by `(W-1, H-1)` on the way in and scaled back to pixels on the way out.

**Why not project the 3D output?** The projection would need camera intrinsics, and any depth or focal error would move the 2D point. The 2D output avoids both.

**Long videos.** Videos over 32 frames use the clip assembly of Open-D4RT: for each target frame, the clip holds the query frame and the frames just before the target. As with VGGT, no prediction is propagated.

### What the two have in common

- Neither model was designed as a 2D tracker for dynamic videos. In the D4RT paper, 2D position is an auxiliary training loss; in the Open-D4RT configuration its weight is 0.1, against 1.0 for the 3D loss. The VGGT paper states that the model "was not designed for dynamic scenes".
- **The TAP-Vid scores of the VGGT paper (Table 8) are not for the model we use.** They come from CoTracker2 with VGGT features, fine-tuned as a whole on Kubric.

## Q5: All methods on the same sample

![Q5 figure](2d/q5_dance-twirl.png)

`dance-twirl` is a DAVIS video outside the tuning set: a dancer turns in front of a crowd while the camera pans. The figure shows the same 12 of 25 points and the same 4 frames for the ground truth, the 6 baselines, VGGT and D4RT. The scores printed on the left cover all 25 points and the whole video.

To go beyond the 12 points drawn, the table separates points fixed in the world (mostly the crowd) from points on the dancer. Errors are in pixels on the 256×256 evaluation grid. "Missed" is the share of visible points predicted as occluded.

| Method | Fixed (15 points): median error | Missed | Moving (6 points): median error | Missed | Occluded points called visible |
|---|---:|---:|---:|---:|---:|
| Lucas-Kanade | 57.9 | 19% | 22.2 | 22% | 66% |
| DINOv3 similarity | 3.8 | 25% | 5.2 | 10% | 51% |
| DINOv3 prototype | 3.9 | 19% | 5.2 | 9% | 57% |
| LK + DINOv3 | 8.7 | 46% | 6.4 | 9% | 49% |
| DINOv3 + constant velocity | 3.5 | 4% | 7.8 | 34% | 91% |
| CoTracker3 | 0.8 | 0% | 2.2 | 63% | 3% |
| VGGT | 1.3 | 9% | 103.2 | 76% | 13% |
| D4RT | 7.8 | 86% | 10.4 | 31% | 25% |

- **VGGT splits the scene in two.** It is the second most accurate method on the crowd and by far the worst on the dancer. In the figure, the dancer's points end up far to her right. This matches the weakness found in Step 1: [independently moving points](../docs/vggt_step1_findings.md).
- **D4RT fails on visibility more than on position.** It declares 86% of the visible crowd points occluded, which explains its AJ of 0.09 despite a median error of about 8 pixels. Its positions are close but not precise.
- **Lucas-Kanade loses the crowd.** The dancer passes in front of it, and in the figure several crowd points stick to her and move with her. LK has no memory of what the point looked like.
- **The DINOv3 methods find the right region but not the exact pixel**, as expected from features on a 16-pixel patch grid. The figure also shows jumps between similar spectators.
- **Constant velocity trades one error for another.** It misses few crowd points, but calls 91% of the occluded points visible.
- **CoTracker3 is the most accurate on both groups.** Its weak spot is the dancer, where it declares 63% of the visible points occluded.

This is one video, chosen to illustrate behaviour. The fixed and moving labels are the automatic candidates of Step 1A, not reviewed by hand; the four remaining points are uncertain or unlabelled. The table is made by `python -m scripts.analyze_q5` and is a diagnostic, not a benchmark score.

## Q6: Results on TAP-Vid DAVIS

**Protocol.** Full videos, each point queried at its first visible frame, 25 videos. The five videos used to tune hyper-parameters are excluded. Scores are averaged over videos. AJ is the average Jaccard, APD the average position accuracy of visible points (<δ_avg) and OA the occlusion accuracy.

| Method | AJ | APD | OA |
|---|---:|---:|---:|
| Static (reference) | 0.077 | 0.155 | 0.729 |
| Lucas-Kanade | 0.351 | 0.523 | 0.746 |
| DINOv3 similarity | 0.312 | 0.453 | 0.763 |
| DINOv3 prototype | 0.309 | 0.449 | 0.767 |
| LK + DINOv3 | 0.411 | 0.537 | 0.763 |
| DINOv3 + constant velocity | 0.291 | 0.433 | 0.799 |
| CoTracker3 | **0.607** | **0.755** | **0.873** |
| VGGT | 0.247 | 0.356 | 0.607 |
| D4RT (Open-D4RT) | 0.309 | 0.473 | 0.766 |

"Static" never moves the point and always calls it visible. Its OA of 0.729 is simply the share of visible points, so it is the level to beat on OA.

The differences below are paired over the 25 videos, with 95% bootstrap intervals.

| Comparison | AJ difference | Interval | Better on |
|---|---:|---:|---:|
| CoTracker3 vs LK + DINOv3 | +0.196 | [0.155, 0.243] | 25 of 25 |
| LK + DINOv3 vs Lucas-Kanade | +0.060 | [0.016, 0.101] | 19 of 25 |
| LK + DINOv3 vs DINOv3 similarity | +0.099 | [0.067, 0.133] | 22 of 25 |
| DINOv3 prototype vs similarity | -0.003 | [-0.008, 0.001] | 13 of 25 |
| Constant velocity vs similarity | -0.020 | [-0.042, -0.001] | 7 of 25 |
| Lucas-Kanade vs VGGT | +0.104 | [0.028, 0.178] | 17 of 25 |
| D4RT vs VGGT | +0.062 | [-0.013, 0.132] | 18 of 25 |
| D4RT vs Lucas-Kanade | -0.042 | [-0.104, 0.022] | 10 of 25 |

### What the results support

1. **The specialised tracker wins clearly.** CoTracker3 beats the best hand-made baseline on every video.
2. **Combining LK and DINOv3 pays off.** The combination beats both of its parts in AJ. Its gain over LK in APD (+0.014) is not conclusive, so the benefit does not come clearly from position alone.
3. **The two other DINOv3 variants bring nothing in AJ.** The prototype is equivalent to plain similarity, and constant velocity is slightly worse. Tuning pointed the same way: it preferred a single-feature prototype and a wide search window.
4. **Stock VGGT has the lowest AJ of all real methods, and it is very uneven.** AJ goes from 0.01 (`bmx-trees`) to 0.74 (`blackswan`). Its gaps to D4RT and to constant velocity are not conclusive in AJ. Its OA is below the static reference (-0.122, [-0.237, -0.015]): averaged over the videos, it wrongly hides more visible points than it correctly detects occluded ones.
5. **D4RT is on par with the simple baselines.** We cannot separate it from Lucas-Kanade or DINOv3 similarity on any of the three metrics.

### Our interpretation

These explanations fit the results but were not tested separately.

- **VGGT:** its tracking head was trained to match points across views of rigid scenes. Points that follow the camera motion are tracked well, and points that move on their own are not. Step 1A supports this on the same 25 videos, with a different query protocol. The block-wise inference may also cost some accuracy.
- **D4RT:** each query is decoded once, with no iterative refinement against local image features as in CoTracker3, and the input is only 256×256. Both limit fine precision. This motivates our [Step 4 extension](extension_analysis.md).

### Limits

- 25 videos is a small sample, and the intervals only cover the choice of videos.
- D4RT results are for the community re-implementation, not for the model of the paper.
- Hyper-parameters were tuned on five videos for the DINOv3 and LK baselines and for VGGT's visibility rule. CoTracker3 and D4RT keep their default thresholds (0.9 and 0.5).
- The scores of Step 1A use another protocol (only points visible in frame 0) and must not be compared with this table.

## Reproduce

```bash
DAVIS=data/tapvid_davis/tapvid_davis/tapvid_davis.pkl
python -m scripts.evaluate --task 2d --data $DAVIS --tracker <name> --subset configs/subsets/davis_no_tuning.txt
python -m scripts.make_2d_table                       # Q6 table
python -m scripts.compare_runs results/2d/vggt_davis_no_tuning.csv results/2d/lk_davis_no_tuning.csv
python -m scripts.make_2d_qualitative --data $DAVIS --sequence dance-twirl \
    --trackers lk,dino_sim,dino_proto,lk_dino,dino_cv,cotracker3,vggt,d4rt   # Q5 figure
python -m scripts.analyze_q5 --data $DAVIS            # Q5 diagnostic table
```

The D4RT row uses the `d4rt_stock` tracker: the same weights as `d4rt`, run in fp16 inside the main process, which needs less memory. The Q5 figure uses `d4rt`; both give an AJ of 0.09 on `dance-twirl`.
