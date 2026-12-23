#!/usr/bin/env bash
# P0-1 R-sym-paired 评测：真实头 v2 时间线（slot_cap=50）的训练/评测配对。
# 顺序：零样本同通道基线（arm2）→ 配对训练检查点；各含 REALCOUNT 18 与 v4 60，
# 另加配对检查点的无符号诊断（检验增益是否来自符号通道本身）。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY=python3
HEAD=results/presence_head_real_v2.pt
CKPT=results/peft_lora_rsym_paired/ckpt_final.pt

run () {  # run <manifest> <ckpt> <out> <extra...>
  local man=$1 ck=$2 out=$3; shift 3
  echo "=== $out"
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

# 1) 零样本 arm2 + 真实头时间线（同通道基线）
run data/realcount_v1/manifest_eval.jsonl results/arm2_run/ckpt_final.pt \
    results/eval_realcount/rsym_deploy_arm2_realv2cap50 \
    --event-symbols --presence-head "$HEAD" --slot-cap 50
run data/count_v4/manifest_eval.jsonl results/arm2_run/ckpt_final.pt \
    results/eval_count_v4/rsym_deploy_arm2_realv2cap50 \
    --event-symbols --presence-head "$HEAD" --slot-cap 50

# 2) 配对训练检查点 + 同一时间线（主臂）
run data/realcount_v1/manifest_eval.jsonl "$CKPT" \
    results/eval_realcount/peft_lora_rsym_paired \
    --event-symbols --presence-head "$HEAD" --slot-cap 50
run data/count_v4/manifest_eval.jsonl "$CKPT" \
    results/eval_count_v4/peft_lora_rsym_paired \
    --event-symbols --presence-head "$HEAD" --slot-cap 50

# 3) 诊断：配对检查点、无符号（与 peft_lora_expanded 裸视频同条件）
run data/realcount_v1/manifest_eval.jsonl "$CKPT" \
    results/eval_realcount/peft_lora_rsym_paired_nosym
run data/count_v4/manifest_eval.jsonl "$CKPT" \
    results/eval_count_v4/peft_lora_rsym_paired_nosym
