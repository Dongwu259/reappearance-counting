#!/usr/bin/env bash
# Rerun ONLY the interrupted shuffled-symbol seed 43, with sleep prevention.
# The full-oracle seed 43 is already complete; do not rerun it.
set -euo pipefail
cd "$(dirname "$0")/.."

# Self-wrap in caffeinate: -d display, -i idle, -m disk, -s system (AC), -u user active.
if [ -z "${CAFFEINATED:-}" ]; then
  exec caffeinate -dimsu env CAFFEINATED=1 bash "$0" "$@"
fi

PY=.venv/bin/python3
INIT=results/arm2_run/ckpt_final.pt
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl
CLEAN=data/realcount_v1/manifest_train_expanded_clean.jsonl
LOG=results/seed_shuf_s43_rerun.log
OUT=results/peft_lora_clean_shuf_e3_s43_rerun

exec >>"$LOG" 2>&1
echo "===== shuffled seed43 rerun start $(date '+%F %T') ====="

$PY scripts/train_m2.py \
  --manifest "$CLEAN" --model models/Qwen2.5-Omni-7B --videomae models/videomae-base \
  --out "$OUT" --epochs 3 --lr 2e-5 --unfreeze-blocks 0 --pool grid \
  --aux-head --aux-weight 0.5 --diff-channel --lr-fresh 5e-4 --window-s 4.0 \
  --init-ckpt "$INIT" --unfreeze-llm 0 --lr-llm 1e-5 \
  --lora-rank 16 --lora-dropout 0.05 --lora-targets attn --lora-layers 0 \
  --lr-lora 1e-4 --freeze-connector --save-llm-top 4 --seed 43 \
  --event-symbols --symbols-source gt --symbol-flip-p 1.0 --symbol-slot-cap 50
rm -f "$OUT/ckpt_latest.pt"

$PY scripts/eval_motion_qa.py \
  --manifest "$RE" --ckpt "$OUT/ckpt_final.pt" \
  --out results/eval_realcount/seed_shuf_e3_s43_gt \
  --event-symbols-gt --slot-cap 50

$PY scripts/eval_motion_qa.py \
  --manifest "$V4" --ckpt "$OUT/ckpt_final.pt" \
  --out results/eval_count_v4/seed_shuf_e3_s43_gt \
  --event-symbols-gt --slot-cap 50

echo "===== shuffled seed43 rerun done $(date '+%F %T') ====="
