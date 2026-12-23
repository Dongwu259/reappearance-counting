#!/usr/bin/env bash
# Control group 1 for the REALCOUNT 3-epoch claims.
#
# Four 3-epoch LoRA readers, all initialized from the arm2 reader:
#   1. no symbols            -> is the gain just in-domain training?
#   2. shuffled symbols      -> does the reader use symbol content?
#   3. sequence-disjoint GT  -> does the 100% survive without same-sequence clips?
#   4. deployed-head 3 epoch -> is the 72.2% head arm budget-limited?
# Then cross-evaluations (oracle-trained on head timelines, head-trained on GT).
#
# Sequential on one M5 Pro; ~15 h total. Logs: results/control_group1.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
INIT=results/arm2_run/ckpt_final.pt
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl
HEAD=results/presence_head_real_v2.pt
LOG=results/control_group1.log

exec >>"$LOG" 2>&1
echo "===== control group 1 start $(date '+%F %T') ====="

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
  if [ -f "$out/summary.json" ]; then
    echo "===== SKIP EVAL $out (exists) ====="
    return
  fi
  echo "===== EVAL $out $(date '+%F %T') ====="
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

NOSYM=results/peft_lora_ctrl_nosym_e3
SHUF=results/peft_lora_ctrl_shuffled_e3
SEQ=results/peft_lora_ctrl_seqdisj_e3
HEADE3=results/peft_lora_ctrl_head_e3

# 1) no symbols: same 145 windows, same LoRA, 3 epochs
train "$NOSYM" data/realcount_v1/manifest_train_expanded.jsonl 3
evaluate "$RE" "$NOSYM/ckpt_final.pt" results/eval_realcount/ctrl_nosym_e3_nosym
evaluate "$V4" "$NOSYM/ckpt_final.pt" results/eval_count_v4/ctrl_nosym_e3_nosym

# 2) sequence-disjoint oracle timelines (117 windows from 19 non-eval sequences)
train "$SEQ" data/realcount_v1/manifest_train_seqdisjoint.jsonl 3 \
  --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50
evaluate "$RE" "$SEQ/ckpt_final.pt" results/eval_realcount/ctrl_seqdisj_e3_gt \
  --event-symbols-gt --slot-cap 50
evaluate "$RE" "$SEQ/ckpt_final.pt" results/eval_realcount/ctrl_seqdisj_e3_head \
  --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$V4" "$SEQ/ckpt_final.pt" results/eval_count_v4/ctrl_seqdisj_e3_gt \
  --event-symbols-gt --slot-cap 50

# 3) deployed-head timelines, 3 epochs (2-epoch reference: 72.2%)
train "$HEADE3" data/realcount_v1/manifest_train_expanded.jsonl 3 \
  --event-symbols --symbols-source head --presence-head "$HEAD" \
  --symbol-flip-p 0.1 --symbol-slot-cap 50
evaluate "$RE" "$HEADE3/ckpt_final.pt" results/eval_realcount/ctrl_head_e3_head \
  --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$RE" "$HEADE3/ckpt_final.pt" results/eval_realcount/ctrl_head_e3_gt \
  --event-symbols-gt --slot-cap 50
evaluate "$RE" "$HEADE3/ckpt_final.pt" results/eval_realcount/ctrl_head_e3_nosym
evaluate "$V4" "$HEADE3/ckpt_final.pt" results/eval_count_v4/ctrl_head_e3_head \
  --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$V4" "$HEADE3/ckpt_final.pt" results/eval_count_v4/ctrl_head_e3_nosym

# 4) shuffled GT symbols every slot (content-free timeline, same length)
train "$SHUF" data/realcount_v1/manifest_train_expanded.jsonl 3 \
  --event-symbols --symbols-source gt --symbol-flip-p 1.0 --symbol-slot-cap 50
evaluate "$RE" "$SHUF/ckpt_final.pt" results/eval_realcount/ctrl_shuf_e3_gt \
  --event-symbols-gt --slot-cap 50
evaluate "$RE" "$SHUF/ckpt_final.pt" results/eval_realcount/ctrl_shuf_e3_head \
  --event-symbols --presence-head "$HEAD" --slot-cap 50

# cross-evaluations of the existing 3-epoch oracle reader and 2-epoch head reader
evaluate "$RE" results/peft_lora_rsym_oracle_e3/ckpt_final.pt \
  results/eval_realcount/p04_oracle_e3_headtest \
  --event-symbols --presence-head "$HEAD" --slot-cap 50
evaluate "$RE" results/peft_lora_rsym_paired_e2/ckpt_final.pt \
  results/eval_realcount/p04_head_e2_gteval \
  --event-symbols-gt --slot-cap 50

echo "===== control group 1 done $(date '+%F %T') ====="
