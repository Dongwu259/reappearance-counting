#!/usr/bin/env bash
# Re-run the oracle-timeline arms on the repaired REALCOUNT training manifest.
#
# The original manifest had 64/145 windows whose episode ends were written to
# the clip end (overlapping episodes). The repaired manifest recomputes every
# episode from VOT GT. Head-timeline and no-symbol arms are unaffected and are
# not re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
INIT=results/arm2_run/ckpt_final.pt
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl
FIX=data/realcount_v1/manifest_train_expanded_fixed.jsonl
SEQ=data/realcount_v1/manifest_train_seqdisjoint_fixed.jsonl
LOG=results/episode_fix_rerun.log

exec >>"$LOG" 2>&1
echo "===== episode-fix rerun start $(date '+%F %T') ====="

train () {
  local out=$1 man=$2 ep=$3; shift 3
  echo "===== TRAIN $out $(date '+%F %T') ====="
  $PY scripts/train_m2.py \
    --manifest "$man" --model models/Qwen2.5-Omni-7B --videomae models/videomae-base \
    --out "$out" --epochs "$ep" --lr 2e-5 --unfreeze-blocks 0 --pool grid \
    --aux-head --aux-weight 0.5 --diff-channel --lr-fresh 5e-4 --window-s 4.0 \
    --init-ckpt "$INIT" --unfreeze-llm 0 --lr-llm 1e-5 \
    --lora-rank 16 --lora-dropout 0.05 --lora-targets attn --lora-layers 0 \
    --lr-lora 1e-4 --freeze-connector --save-llm-top 4 --seed 42 \
    --event-symbols --symbols-source gt --symbol-flip-p 0.0 --symbol-slot-cap 50 "$@"
  rm -f "$out/ckpt_latest.pt"
  echo "===== TRAIN DONE $out $(date '+%F %T') ====="
}

evaluate () {
  local man=$1 ck=$2 out=$3; shift 3
  if [ -f "$out/summary.json" ]; then echo "===== SKIP $out"; return; fi
  echo "===== EVAL $out $(date '+%F %T') ====="
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

E3=results/peft_lora_oracle_fixed_e3
SEQFIX=results/peft_lora_seqdisj_fixed_e3
E1=results/peft_lora_oracle_fixed_e1

train "$E3" "$FIX" 3
evaluate "$RE" "$E3/ckpt_final.pt" results/eval_realcount/oracle_fixed_e3_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$E3/ckpt_final.pt" results/eval_count_v4/oracle_fixed_e3_gt --event-symbols-gt --slot-cap 50

train "$SEQFIX" "$SEQ" 3
evaluate "$RE" "$SEQFIX/ckpt_final.pt" results/eval_realcount/seqdisj_fixed_e3_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$SEQFIX/ckpt_final.pt" results/eval_count_v4/seqdisj_fixed_e3_gt --event-symbols-gt --slot-cap 50

train "$E1" "$FIX" 1
evaluate "$RE" "$E1/ckpt_final.pt" results/eval_realcount/oracle_fixed_e1_gt --event-symbols-gt --slot-cap 50
evaluate "$V4" "$E1/ckpt_final.pt" results/eval_count_v4/oracle_fixed_e1_gt --event-symbols-gt --slot-cap 50

echo "===== episode-fix rerun done $(date '+%F %T') ====="
