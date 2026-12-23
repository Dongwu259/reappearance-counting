#!/usr/bin/env bash
# P0-1 R-sym-paired 的 2x2 交叉评测。
#   stage 1: REALCOUNT 上的零样本/配对训练 × head/oracle 时间线（arm2 与主检查点）
#   stage 2: oracle 时间线训练的检查点（需先跑完 results/peft_lora_rsym_oracle）+ v4 保留
# 所有时间线均为 slot_cap=50，与真实长 clip 的训练分布对齐。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY=python3
HEAD=results/presence_head_real_v2.pt
HEAD_CKPT=results/peft_lora_rsym_paired/ckpt_final.pt
ORACLE_CKPT=results/peft_lora_rsym_oracle/ckpt_final.pt
STAGE=${1:-1}

run () {  # run <manifest> <ckpt> <out> <extra...>
  local man=$1 ck=$2 out=$3; shift 3
  echo "=== $out"
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

if [ "$STAGE" = 1 ]; then
  RE=data/realcount_v1/manifest_eval.jsonl
  # 同通道零样本基线：arm2 + 真实头时间线
  run "$RE" results/arm2_run/ckpt_final.pt \
      results/eval_realcount/rsym_deploy_arm2_realv2cap50 \
      --event-symbols --presence-head "$HEAD" --slot-cap 50
  # 主臂：head 时间线训练 + head 时间线评测
  run "$RE" "$HEAD_CKPT" results/eval_realcount/peft_lora_rsym_paired \
      --event-symbols --presence-head "$HEAD" --slot-cap 50
  # 主检查点 × oracle 时间线（检验是否学到符号语义而非头噪声）
  run "$RE" "$HEAD_CKPT" results/eval_realcount/peft_lora_rsym_paired_gteval \
      --event-symbols-gt --slot-cap 50
  # 零样本 arm2 × oracle 时间线（cap50，补齐 2x2 单元格）
  run "$RE" results/arm2_run/ckpt_final.pt \
      results/eval_realcount/rsym_oracle_arm2_cap50 \
      --event-symbols-gt --slot-cap 50
elif [ "$STAGE" = 2 ]; then
  RE=data/realcount_v1/manifest_eval.jsonl
  V4=data/count_v4/manifest_eval.jsonl
  # oracle 训练的检查点：同分布 / 交叉噪声
  run "$RE" "$ORACLE_CKPT" results/eval_realcount/peft_lora_rsym_oracle \
      --event-symbols-gt --slot-cap 50
  run "$RE" "$ORACLE_CKPT" results/eval_realcount/peft_lora_rsym_oracle_headeval \
      --event-symbols --presence-head "$HEAD" --slot-cap 50
  # 诊断：head 训练检查点的裸视频读取（与 peft_lora_expanded 同条件）
  run "$RE" "$HEAD_CKPT" results/eval_realcount/peft_lora_rsym_paired_nosym
  # v4 保留（配对条件）
  run "$V4" "$HEAD_CKPT" results/eval_count_v4/peft_lora_rsym_paired \
      --event-symbols --presence-head "$HEAD" --slot-cap 50
  run "$V4" "$HEAD_CKPT" results/eval_count_v4/peft_lora_rsym_paired_gteval \
      --event-symbols-gt --slot-cap 50
  run "$V4" "$ORACLE_CKPT" results/eval_count_v4/peft_lora_rsym_oracle \
      --event-symbols-gt --slot-cap 50
  run "$V4" "$ORACLE_CKPT" results/eval_count_v4/peft_lora_rsym_oracle_headeval \
      --event-symbols --presence-head "$HEAD" --slot-cap 50
else
  echo "usage: $0 [1|2]" >&2; exit 2
fi
