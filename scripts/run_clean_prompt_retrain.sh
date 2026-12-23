#!/usr/bin/env bash
# Minimal class cleanup: reclassify following/liverRun -> car and dragon -> dog
# in the repaired manifest (29 windows), keep all 145 windows, and retrain the
# Table 5/6 core arms. Head-timeline arms use the unchanged deployed head.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python3
INIT=results/arm2_run/ckpt_final.pt
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl
CLEAN=data/realcount_v1/manifest_train_expanded_clean.jsonl
SEQ=data/realcount_v1/manifest_train_seqdisjoint_clean.jsonl
HEAD=results/presence_head_real_v2.pt
LOG=results/clean_prompt_retrain.log

exec >>"$LOG" 2>&1
echo "===== clean-prompt retrain start $(date '+%F %T') ====="

train () {  # train <out> <manifest> <epochs> [extra...]
  local out=$1 man=$2 ep=$3; shift 3
  echo "===== TRAIN $out $(date '+%F %T') ====="
  $PY scripts/train_m2.py \
    --manifest "$man" --model models/Qwen2.5-Omni-7B --videomae models/videomae-base \
    --out "$out" --epochs "$ep" --lr 2e-5 --unfreeze-blocks 0 --pool grid \
    --aux-head --aux-weight 0.5 --diff-channel --lr-fresh 5e-4 --window-s 4.0 \
    --init-ckpt "$INIT" --unfreeze-llm 0 --lr-llm 1e-5 \
    --lora-rank 16 --lora-dropout 0.05 --lora-targets attn --lora-layers 0 \
    --lr-lora 1e-4 --freeze-connector --save-llm-top 4 --seed 42 "$@"
  rm -f "$out/ckpt_latest.pt"
  echo "===== TRAIN DONE $out $(date '+%F %T') ====="
}

evaluate () {  # evaluate <manifest> <ckpt> <out> [extra...]
  local man=$1 ck=$2 out=$3; shift 3
  if [ -f "$out/summary.json" ]; then echo "===== SKIP $out"; return; fi
  echo "===== EVAL $out $(date '+%F %T') ====="
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

O1=results/peft_lora_clean_oracle_e1
H1=results/peft_lora_clean_head_e1
O3=results/peft_lora_clean_oracle_e3
SQ=results/peft_lora_clean_seqdisj_e3
NS=results/peft_lora_clean_nosym_e3
SH=results/peft_lora_clean_shuf_e3
H2=results/peft_lora_clean_head_e2

# 1-epoch paired table
train "$O1" "$CLEAN" 1 --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50
evaluate "$RE" "$O1/ckpt_final.pt" results/eval_realcount/clean_oracle_e1_gt --event-symbols-gt --slot-cap 50
evaluate "$RE" "$O1/ckpt_final.pt" results/eval_realcount/clean_oracle_e1_head --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$V4" "$O1/ckpt_final.pt" results/eval_count_v4/clean_oracle_e1_gt --event-symbols-gt --slot-cap 50

train "$H1" "$CLEAN" 1 --event-symbols --symbols-source head --presence-head "$HEAD" --symbol-flip-p 0.1 --symbol-slot-cap 50
evaluate "$RE" "$H1/ckpt_final.pt" results/eval_realcount/clean_head_e1_head --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$RE" "$H1/ckpt_final.pt" results/eval_realcount/clean_head_e1_gt --event-symbols-gt --slot-cap 50

# 3-epoch oracle, full and sequence-disjoint
train "$O3" "$CLEAN" 3 --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50
evaluate "$RE" "$O3/ckpt_final.pt" results/eval_realcount/clean_oracle_e3_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$O3/ckpt_final.pt" results/eval_count_v4/clean_oracle_e3_gt --event-symbols-gt --slot-cap 50

train "$SQ" "$SEQ" 3 --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50
evaluate "$RE" "$SQ/ckpt_final.pt" results/eval_realcount/clean_seqdisj_e3_gt --event-symbols-gt --slot-cap 50
evaluate "$RE" "$SQ/ckpt_final.pt" results/eval_realcount/clean_seqdisj_e3_head --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$V4" "$SQ/ckpt_final.pt" results/eval_count_v4/clean_seqdisj_e3_gt --event-symbols-gt --slot-cap 50

# no-symbol and shuffled controls
train "$NS" "$CLEAN" 3
evaluate "$RE" "$NS/ckpt_final.pt" results/eval_realcount/clean_nosym_e3_nosym
evaluate "$V4" "$NS/ckpt_final.pt" results/eval_count_v4/clean_nosym_e3_nosym

train "$SH" "$CLEAN" 3 --event-symbols --symbols-source gt --symbol-flip-p 1.0 --symbol-slot-cap 50
evaluate "$RE" "$SH/ckpt_final.pt" results/eval_realcount/clean_shuf_e3_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$SH/ckpt_final.pt" results/eval_count_v4/clean_shuf_e3_gt --event-symbols-gt --slot-cap 50

# deployed-head reader (2 epochs; the 3-epoch arm is dropped as a weak control)
train "$H2" "$CLEAN" 2 --event-symbols --symbols-source head --presence-head "$HEAD" --symbol-flip-p 0.1 --symbol-slot-cap 50
evaluate "$RE" "$H2/ckpt_final.pt" results/eval_realcount/clean_head_e2_head --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$RE" "$H2/ckpt_final.pt" results/eval_realcount/clean_head_e2_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$H2/ckpt_final.pt" results/eval_count_v4/clean_head_e2_head --event-symbols --presence-head "$HEAD" --slot-cap 50

echo "===== clean-prompt retrain done $(date '+%F %T') ====="
