#!/usr/bin/env bash
# Step 4 evaluations (D4RT stock vs fine-tuned decoders), then the training-length ablation.
# Run from the repo root: bash scripts/run_extension_eval.sh
# Every evaluation uses --resume, so the script can be stopped and restarted at any point.
set -u
PY=${PYTHON:-.venv/Scripts/python.exe}  # set PYTHON to use another interpreter
LOG=cache/logs/extension
mkdir -p "$LOG"
DAVIS=data/tapvid_davis/tapvid_davis/tapvid_davis.pkl
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG/run.log"; }
run() {  # name, command...
  local name=$1; shift
  stamp "start $name"
  "$@" >> "$LOG/$name.log" 2>&1
  local code=$?
  stamp "end $name (exit $code)"
  return $code
}
done_csv() { [ -f "$1" ]; }

for t in d4rt_stock d4rt_lora_r8 d4rt_lora_r16 d4rt_heads; do
  done_csv results/2d/${t}_davis_no_tuning.csv && continue
  run eval2d_$t $PY -m scripts.evaluate --task 2d --data $DAVIS --tracker $t \
      --subset configs/subsets/davis_no_tuning.txt --resume
done
for t in d4rt_stock d4rt_lora_r8 d4rt_lora_r16; do
  done_csv results/3d/${t}_extension_3d_single_clip.csv && continue
  run eval3d_$t $PY -m scripts.evaluate --task 3d --data data/tapvid3d --tracker $t \
      --subset configs/subsets/extension_3d_single_clip.txt --resume
done
# Training-length ablation: LoRA r8 for 5000 steps instead of 1500
if [ ! -f "$LOG/lora_r8_long.trained" ]; then
  run train_lora_r8_long $PY -m scripts.train_d4rt_lora --mode lora --rank 8 --steps 5000 \
      --out checkpoints/d4rt_lora/lora_r8_long.pt && touch "$LOG/lora_r8_long.trained"
fi
if [ -f "$LOG/lora_r8_long.trained" ] && ! done_csv results/2d/d4rt_lora_r8_long_davis_no_tuning.csv; then
  run eval2d_d4rt_lora_r8_long $PY -m scripts.evaluate --task 2d --data $DAVIS --tracker d4rt_lora_r8_long \
      --subset configs/subsets/davis_no_tuning.txt --resume
fi
stamp "all done"
