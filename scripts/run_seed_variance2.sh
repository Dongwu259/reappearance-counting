#!/usr/bin/env bash
# Complete the seed-variance picture: full-145 oracle and shuffled-symbol
# controls still have only seed 42. Run seed 43 for both, sequentially.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python3
INIT=results/arm2_run/ckpt_final.pt
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl
CLEAN=data/realcount_v1/manifest_train_expanded_clean.jsonl
LOG=results/seed_variance2.log

exec >>"$LOG" 2>&1
echo "===== seed variance 2 start $(date '+%F %T') ====="

train () {  # train <out> <manifest> <epochs> <seed> [extra...]
  local out=$1 man=$2 ep=$3 seed=$4; shift 4
  echo "===== TRAIN $out seed=$seed $(date '+%F %T') ====="
  $PY scripts/train_m2.py \
    --manifest "$man" --model models/Qwen2.5-Omni-7B --videomae models/videomae-base \
    --out "$out" --epochs "$ep" --lr 2e-5 --unfreeze-blocks 0 --pool grid \
    --aux-head --aux-weight 0.5 --diff-channel --lr-fresh 5e-4 --window-s 4.0 \
    --init-ckpt "$INIT" --unfreeze-llm 0 --lr-llm 1e-5 \
    --lora-rank 16 --lora-dropout 0.05 --lora-targets attn --lora-layers 0 \
    --lr-lora 1e-4 --freeze-connector --save-llm-top 4 --seed "$seed" "$@"
  rm -f "$out/ckpt_latest.pt"
  echo "===== TRAIN DONE $out $(date '+%F %T') ====="
}

evaluate () {  # evaluate <manifest> <ckpt> <out> [extra...]
  local man=$1 ck=$2 out=$3; shift 3
  if [ -f "$out/summary.json" ]; then echo "===== SKIP $out"; return; fi
  echo "===== EVAL $out $(date '+%F %T') ====="
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

# Full-145 oracle, 3 epochs, seed 43.
O3=results/peft_lora_clean_oracle_e3_s43
train "$O3" "$CLEAN" 3 43 --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50
evaluate "$RE" "$O3/ckpt_final.pt" results/eval_realcount/seed_oracle_e3_s43_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$O3/ckpt_final.pt" results/eval_count_v4/seed_oracle_e3_s43_gt --event-symbols-gt --slot-cap 50

# Shuffled-symbol control, 3 epochs, seed 43.
SH=results/peft_lora_clean_shuf_e3_s43
train "$SH" "$CLEAN" 3 43 --event-symbols --symbols-source gt --symbol-flip-p 1.0 --symbol-slot-cap 50
evaluate "$RE" "$SH/ckpt_final.pt" results/eval_realcount/seed_shuf_e3_s43_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$SH/ckpt_final.pt" results/eval_count_v4/seed_shuf_e3_s43_gt --event-symbols-gt --slot-cap 50

echo "===== seed variance 2 done $(date '+%F %T') ====="
