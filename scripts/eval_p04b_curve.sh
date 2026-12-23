#!/usr/bin/env bash
# P0-4b 部署头时间线学习曲线：2 epoch / 290 步，每 50 步快照。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
PY=python3
DIR=results/peft_lora_rsym_paired_e2
RE=data/realcount_v1/manifest_eval.jsonl
V4=data/count_v4/manifest_eval.jsonl

run () {
  local man=$1 ck=$2 out=$3; shift 3
  if [ -f "$out/summary.json" ]; then echo "=== skip $out"; return; fi
  echo "=== $out"
  $PY scripts/eval_motion_qa.py --manifest "$man" --ckpt "$ck" --out "$out" "$@"
}

for s in 50 100 150 200 250; do
  run "$RE" "$DIR/ckpt_step$s.pt" "results/eval_realcount/p04_head_e2_s$s" \
      --event-symbols --presence-head results/presence_head_real_v2.pt --slot-cap 50
done
run "$RE" "$DIR/ckpt_final.pt" results/eval_realcount/p04_head_e2_final \
    --event-symbols --presence-head results/presence_head_real_v2.pt --slot-cap 50
for tag in 150 final; do
  if [ "$tag" = final ]; then ck="$DIR/ckpt_final.pt"; else ck="$DIR/ckpt_step$tag.pt"; fi
  run "$V4" "$ck" "results/eval_count_v4/p04_head_e2_$tag" \
      --event-symbols --presence-head results/presence_head_real_v2.pt --slot-cap 50
done
