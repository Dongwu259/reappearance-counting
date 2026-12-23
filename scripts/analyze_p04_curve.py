#!/usr/bin/env python3
"""P0-4 学习曲线汇总：训练 loss + REALCOUNT 逐快照准确率/by-k/预测计数。

用法：python3 scripts/analyze_p04_curve.py
产物：docs/paper/P04_LEARNING_CURVE.md
"""
import json
import re
from collections import Counter
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
OPT = re.compile(r"\(([ABC])\)\s*(\d+)\s*次")
MAN = {json.loads(l)["file"]: json.loads(l)
       for l in open(CD / "data/realcount_v1/manifest_eval.jsonl")}


def load(d):
    p = CD / d / "records.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def row(step, d):
    recs = load(d)
    if not recs:
        return None
    acc = sum(r["pred"] == r["gold"] for r in recs) / len(recs)
    by = {}
    nums = Counter()
    for r in recs:
        k = MAN[r["file"]]["k"]
        by.setdefault(k, [0, 0])
        by[k][1] += 1
        by[k][0] += r["pred"] == r["gold"]
        pairs = dict(OPT.findall(MAN[r["file"]]["prompt"]))
        nums[pairs.get(r["pred"], "?")] += 1
    return {"step": step, "acc": round(acc, 4),
            "by_k": " / ".join(f"{by[k][0]}/{by[k][1]}" for k in sorted(by)),
            "pred": ",".join(f"{n}x{c}" for n, c in sorted(nums.items()))}


def main():
    out = CD / "docs/paper/P04_LEARNING_CURVE.md"
    rows = []
    for s in (50, 100, 150, 200, 250, 300, 350, 400):
        r = row(s, f"results/eval_realcount/p04_oracle_e3_s{s}")
        if r:
            rows.append(r)
    r = row(435, "results/eval_realcount/p04_oracle_e3_final")
    if r:
        rows.append(r)
    loss = {}
    lp = CD / "results/peft_lora_rsym_oracle_e3/train_log.jsonl"
    if lp.exists():
        for l in open(lp):
            q = json.loads(l)
            loss[int(q["step"])] = round(float(q["loss10"]), 3)

    lines = ["# P0-4 学习曲线", "",
             "## Oracle 时间线臂（3 epoch / 435 步）", "",
             "同一 145 窗、同一 LoRA 配方；训练与评测时间线均为 GT（slot_cap=50）。",
             "REALCOUNT n=18，chance 33.3%。", "",
             "| step | REALCOUNT | by-k (k=1/2/3) | 预测计数 | train loss10 |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['step']} | {r['acc']*100:.1f}% | {r['by_k']} | "
                     f"{r['pred']} | {loss.get(r['step'], '—')} |")
    if not rows:
        lines.append("| — | 尚无评测结果 | — | — | — |")
    lines += ["", "v4 保留（同条件）：", "",
              "| step | v4 acc |", "|---|---|"]
    for tag in ("150", "300", "final"):
        p = CD / f"results/eval_count_v4/p04_oracle_e3_{tag}/summary.json"
        if p.exists():
            q = json.load(open(p))
            lines.append(f"| {tag} | {q['overall']*100:.1f}% |")

    lines += ["", "## 部署头时间线臂（2 epoch / 290 步）", "",
              "训练与评测时间线均为部署头 v2（同源）。", "",
              "| step | REALCOUNT | by-k (k=1/2/3) | 预测计数 |",
              "|---|---|---|---|"]
    for s in (50, 100, 150, 200, 250):
        r = row(s, f"results/eval_realcount/p04_head_e2_s{s}")
        if r:
            lines.append(f"| {r['step']} | {r['acc']*100:.1f}% | {r['by_k']} | {r['pred']} |")
    r = row(290, "results/eval_realcount/p04_head_e2_final")
    if r:
        lines.append(f"| {r['step']} | {r['acc']*100:.1f}% | {r['by_k']} | {r['pred']} |")
    lines += ["", "v4 保留（部署头条件）：", "", "| step | v4 acc |", "|---|---|"]
    for tag in ("150", "final"):
        p = CD / f"results/eval_count_v4/p04_head_e2_{tag}/summary.json"
        if p.exists():
            q = json.load(open(p))
            lines.append(f"| {tag} | {q['overall']*100:.1f}% |")

    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
