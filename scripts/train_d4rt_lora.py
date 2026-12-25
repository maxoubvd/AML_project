"""Train the D4RT decoder for 2D tracking on Kubric (Step 4 extension, Q12).

The encoder is frozen and never runs: each step reads the cached encoder output
of a few Kubric clips (``scripts/cache_d4rt_memory.py``), samples GT queries,
decodes them and trains the parameters chosen by ``--mode`` (see
``src/models/d4rt_finetune.py``):

- ``heads``: the 2D and visibility heads only (3,843 parameters);
- ``lora``: LoRA adapters of rank ``--rank`` on the 8 decoder blocks, plus the
  two heads (1.39 M parameters at rank 8, 2.79 M at rank 16).

Loss: L1 on the normalised 2D position (where the target is in the image) plus
``--vis-weight`` x BCE on visibility. AdamW (``--lr`` for the LoRA factors,
a much smaller ``--head-lr`` for the linear heads), linear warm-up then cosine decay,
fp16 autocast with gradient scaling, gradient clipping. The model stays in eval
mode (no dropout), so the frozen parts compute what they compute at test time.

Every ``--val-every`` steps the script scores a fixed set of queries on the
Kubric validation split (sequences never used for training) and keeps the
checkpoint with the best validation <delta_avg. DAVIS and TAPVid-3D are never
read here: they stay evaluation sets.

Run from the repo root, for example:

    python -m scripts.train_d4rt_lora --mode lora --rank 8 --out checkpoints/d4rt_lora/lora_r8.pt

The log is written next to the checkpoint (same name, ``.csv``).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.datasets.kubric import KubricMemoryClips
from src.models.d4rt_finetune import (TRAINED_HEADS, loss_2d, make_trainable, query_dict, sample_queries,
                                      save_finetuned)
from src.models.d4rt_inprocess import load_d4rt

THRESHOLDS_PX = (1, 2, 4, 8, 16)


def collate(samples):
    return samples


def to_batch(samples, queries, rng, device):
    """Stack clips and their sampled queries into GPU tensors."""
    picked = [sample_queries(s["uv"], s["visible"], queries, rng) for s in samples]
    batch = {k: torch.from_numpy(np.stack([p[k] for p in picked])).to(device, non_blocking=True)
             for k in picked[0]}
    video = np.stack([s["video"] for s in samples])
    batch["video"] = torch.from_numpy(video).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
    batch["memory"] = torch.from_numpy(np.stack([s["memory"] for s in samples])).to(device)
    return batch


def decode(model, batch):
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        return model.decode_queries(video=batch["video"], query=query_dict(batch), memory=batch["memory"])


@torch.no_grad()
def validate(model, val_set, queries, vis_weight, device, size_px):
    """Fixed queries (seeded per clip) on the validation clips."""
    totals = {"loss": 0.0, "uv_l1": 0.0, "vis_bce": 0.0}
    hits = np.zeros(len(THRESHOLDS_PX))
    visible_count, correct_vis, all_count, err_sum = 0, 0, 0, 0.0
    for index in range(len(val_set)):
        rng = np.random.default_rng(10_000 + index)
        batch = to_batch([val_set[index]], queries, rng, device)
        out = decode(model, batch)
        loss, parts = loss_2d(out, batch, vis_weight)
        totals["loss"] += loss.item()
        totals["uv_l1"] += parts["uv_l1"].item()
        totals["vis_bce"] += parts["vis_bce"].item()
        err = ((out["uv_2d"].float() - batch["target_uv"]) * size_px).norm(dim=-1)
        vis = batch["target_vis"] > 0.5
        e = err[vis]
        visible_count += e.numel()
        err_sum += e.sum().item()
        hits += np.array([(e < t).sum().item() for t in THRESHOLDS_PX])
        correct_vis += ((out["visibility"] > 0) == vis).sum().item()
        all_count += vis.numel()
    n = len(val_set)
    return {
        "val_loss": totals["loss"] / n,
        "val_uv_l1": totals["uv_l1"] / n,
        "val_vis_bce": totals["vis_bce"] / n,
        "val_epe_px": err_sum / max(visible_count, 1),
        "val_delta_avg": float((hits / max(visible_count, 1)).mean()),
        "val_oa": correct_vis / max(all_count, 1),
    }


def learning_rate(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    floor = args.lr * args.final_lr_ratio
    return floor + 0.5 * (args.lr - floor) * (1 + math.cos(math.pi * progress))


def batches(dataset, args, generator):
    """Endless shuffled passes over the training clips."""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_clips, shuffle=True, drop_last=True,
        num_workers=args.workers, collate_fn=collate, generator=generator,
        persistent_workers=args.workers > 0)
    while True:
        yield from loader


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["heads", "lora"], required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: rank, so scale 1)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", type=Path, default=Path("data/kubric"))
    p.add_argument("--cache", type=Path, default=Path("cache/d4rt_memory"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-clips", type=int, default=4)
    p.add_argument("--queries", type=int, default=512, help="queries per clip")
    p.add_argument("--lr", type=float, default=1e-4, help="peak learning rate of the LoRA factors")
    p.add_argument("--head-lr", type=float, default=2e-6,
                   help="peak learning rate of the 2D and visibility heads")
    p.add_argument("--final-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--vis-weight", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-queries", type=int, default=512)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    if args.mode == "heads":
        args.rank, args.alpha = 0, None
    alpha = args.rank if args.alpha is None else args.alpha

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    train_set = KubricMemoryClips(args.clips, args.cache, "train")
    val_set = KubricMemoryClips(args.clips, args.cache, "val")
    size_px = train_set[0]["video"].shape[1] - 1
    print(f"train clips {len(train_set)}, val clips {len(val_set)}", flush=True)

    model = load_d4rt(device=device, with_encoder=False)
    params = make_trainable(model, args.mode, rank=args.rank, alpha=alpha)
    print(f"mode {args.mode}, rank {args.rank}: {sum(p.numel() for p in params):,} trained parameters", flush=True)
    # The heads are linear maps from 1280 features to the output: one Adam step of
    # size lr on every weight can move the prediction by up to ~lr * 1280 (in
    # normalised units, where one pixel is 1/255), so they get their own rate.
    head_lr = args.head_lr
    trained = {id(t) for t in params}
    head_params = [t for name, t in model.named_parameters()
                   if id(t) in trained and any(h in name for h in TRAINED_HEADS)]
    head_ids = {id(t) for t in head_params}
    groups = [{"params": head_params, "scale": head_lr / args.lr}]
    others = [t for t in params if id(t) not in head_ids]
    if others:
        groups.append({"params": others, "scale": 1.0})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    print(f"lr {args.lr:.1e} (LoRA), {head_lr:.1e} (heads: {sum(t.numel() for t in head_params):,} parameters)",
          flush=True)
    scaler = torch.amp.GradScaler("cuda")

    log_path = args.out.with_suffix(".csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["step", "lr", "loss", "uv_l1", "vis_bce", "val_loss", "val_uv_l1", "val_vis_bce",
              "val_epe_px", "val_delta_avg", "val_oa", "seconds"]
    log = open(log_path, "w", newline="")
    writer = csv.DictWriter(log, fieldnames=fields)
    writer.writeheader()

    val = validate(model, val_set, args.val_queries, args.vis_weight, device, size_px)
    best = val["val_delta_avg"]
    writer.writerow({"step": 0, **val, "seconds": 0.0})
    log.flush()
    print("step 0 (stock) " + json.dumps({k: round(v, 4) for k, v in val.items()}), flush=True)
    settings = {k: str(v) for k, v in vars(args).items()}
    save_finetuned(model, args.out, args.mode, args.rank, alpha,
                   extra={"step": 0, **val, "args": settings})

    generator = torch.Generator().manual_seed(args.seed)
    stream = batches(train_set, args, generator)
    running = {"loss": 0.0, "uv_l1": 0.0, "vis_bce": 0.0}
    count = 0
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = learning_rate(step - 1, args)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["scale"]
        batch = to_batch(next(stream), args.queries, rng, device)
        out = decode(model, batch)
        loss, parts = loss_2d(out, batch, args.vis_weight)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
        scaler.step(optimizer)
        scaler.update()
        running["loss"] += loss.item()
        running["uv_l1"] += parts["uv_l1"].item()
        running["vis_bce"] += parts["vis_bce"].item()
        count += 1

        if step % 50 == 0 or step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "lr": lr, **{k: v / count for k, v in running.items()},
                   "seconds": time.perf_counter() - start}
            running = {k: 0.0 for k in running}
            count = 0
            if step % args.val_every == 0 or step == args.steps:
                val = validate(model, val_set, args.val_queries, args.vis_weight, device, size_px)
                row.update(val)
                if val["val_delta_avg"] > best:
                    best = val["val_delta_avg"]
                    save_finetuned(model, args.out, args.mode, args.rank, alpha,
                                   extra={"step": step, **val, "args": settings})
                    row["note"] = "saved"
            writer.writerow({k: row.get(k, "") for k in fields})
            log.flush()
            shown = {k: (f"{v:.2e}" if k == "lr" else round(v, 4)) if isinstance(v, float) else v
                     for k, v in row.items()}
            print(json.dumps(shown), flush=True)
    log.close()
    print(f"best val <delta_avg {best:.4f}; checkpoint {args.out}; peak VRAM "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
