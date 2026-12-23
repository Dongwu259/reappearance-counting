#!/usr/bin/env bash
# P0-4 学习曲线评测：oracle 时间线臂每 50 步快照，REALCOUNT 同条件（GT 时间线）。
# 终态另跑 v4 保留（150/300/终态）。可重复执行：已有 summary.json 的格会跳过。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY=python3
DIR=results/peft_lora_rsym_oracle_e3
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl

run () {  # run <manifest> <ckpt> <out> <extra...>
  local man=$1 ck=$2 out=$3; shift 3
  if [ -f "$out/summary.json" ]; then echo "=== skip $out"; return; fi
  echo "=== $out"
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

for s in 50 100 150 200 250 300 350 400; do
  run "$RE" "$DIR/ckpt_step$s.pt" "results/eval_realcount/p04_oracle_e3_s$s" \
      --event-symbols-gt --slot-cap 50
done
run "$RE" "$DIR/ckpt_final.pt" results/eval_realcount/p04_oracle_e3_final \
    --event-symbols-gt --slot-cap 50

# v4 保留（合成域，带 GT 时间线）
for tag in 150 300 final; do
  if [ "$tag" = final ]; then ck="$DIR/ckpt_final.pt"; else ck="$DIR/ckpt_step$tag.pt"; fi
  run "$V4" "$ck" "results/eval_count_v4/p04_oracle_e3_$tag" \
      --event-symbols-gt --slot-cap 50
done
