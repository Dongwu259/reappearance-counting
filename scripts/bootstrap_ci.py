#!/usr/bin/env python3
"""bootstrap CI：论文全表的置信区间与配对比较（2026-10-14，零成本）。

输入=已落盘的 records.jsonl（file/gold/pred 或 ok 字段），输出：
  1) 单臂表：点估计 + 95% bootstrap CI（B=10000，百分位法）；
  2) 配对比较表：Δ + 95% CI + P(Δ≤0)（同样本配对重采样，方向概率作
     单侧 bootstrap 检验的等价报告——小样本下比 p 值更可读）。
产出 results/bootstrap_ci.md（论文可直接贴）。

用法：python3 scripts/bootstrap_ci.py
"""
import json
from pathlib import Path

import numpy as np

CD = Path(__file__).resolve().parents[1]
B = 10000
rng = np.random.default_rng(20261014)

ARMS_V4 = [
    ("run11", "results/eval_count_v4/run11"),
    ("T1", "results/eval_count_v4/t1"),
    ("30B 零样本", "results/eval_count_v4/base30b_plain"),
    ("30B+E2c", "results/eval_count_v4/e2c_plain"),
    ("A-base", "results/eval_count_v4/abase"),
    ("arm0", "results/eval_count_v4/arm0"),
    ("arm1+head", "results/eval_count_v4/arm1_head"),
    ("arm1+oracle", "results/eval_count_v4/arm1_oracle"),
    ("arm2+oracle", "results/eval_count_v4/arm2_oracle"),
    ("arm2+headv1", "results/eval_count_v4/arm2_head"),
    ("arm2+headv2", "results/eval_count_v4/arm2_headv2"),
    ("arm3+head", "results/eval_count_v4/arm3_head"),
]
PAIRS_V4 = [
    ("arm0", "A-base"), ("arm1+head", "A-base"), ("arm2+oracle", "A-base"),
    ("arm2+headv2", "A-base"), ("arm2+headv2", "arm2+headv1"), ("arm1+head", "arm0"),
]
ARMS_V1X = [
    ("run11", "results/eval_count_v1x/unfz_run11"),
    ("A-base", "results/eval_count_v1x/abase_run"),
    ("arm1", "results/eval_count_v1x/arm1_run"),
    ("arm2", "results/eval_count_v1x/arm2_run"),
    ("arm3", "results/eval_count_v1x/arm3_run"),
]
PAIRS_V1X = [("A-base", "run11"), ("arm2", "A-base"), ("arm1", "A-base")]


def load(d):
    """records.jsonl → {file: 0/1}（ok = pred==gold）。"""
    recs = [json.loads(l) for l in open(Path(d) / "records.jsonl")]
    return {r["file"]: int(r["pred"] == r["gold"]) if r.get("pred") is not None else 0
            for r in recs}


def ci(ok: np.ndarray):
    n = len(ok)
    idx = rng.integers(0, n, size=(B, n))
    means = ok[idx].mean(axis=1)
    return ok.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def paired(a: dict, b: dict, name_a, name_b):
    common = sorted(set(a) & set(b))
    xa = np.array([a[f] for f in common], dtype=float)
    xb = np.array([b[f] for f in common], dtype=float)
    n = len(common)
    idx = rng.integers(0, n, size=(B, n))
    deltas = (xa[idx] - xb[idx]).mean(axis=1)
    d = (xa - xb).mean()
    return d, np.percentile(deltas, 2.5), np.percentile(deltas, 97.5), float((deltas <= 0).mean()), n


def fmt(acc, lo, hi):
    return f"{acc:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    out = ["# bootstrap 置信区间（B=10000，百分位法；配对 Δ 为同样本重采样）", ""]

    for title, arms, pairs in [
        ("v4 计数（n=60，机会 0.333）", ARMS_V4, PAIRS_V4),
        ("v1x 迁移（n=90）", ARMS_V1X, PAIRS_V1X),
    ]:
        data = {}
        out += [f"## {title}", "", "| 臂 | acc [95% CI] | n |", "|---|---|---|"]
        for name, d in arms:
            p = Path(d)
            if not (p / "records.jsonl").exists():
                continue
            data[name] = load(p)
            acc, lo, hi = ci(np.array(list(data[name].values())))
            out.append(f"| {name} | {fmt(acc, lo, hi)} | {len(data[name])} |")
        out += ["", "| 配对比较 | Δ [95% CI] | P(Δ≤0) | n配对 |", "|---|---|---|---|"]
        for a, b in pairs:
            if a in data and b in data:
                d, lo, hi, ple, n = paired(data[a], data[b], a, b)
                out.append(f"| {a} − {b} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {ple:.3f} | {n} |")
        out.append("")

    txt = "\n".join(out)
    (CD / "results/bootstrap_ci.md").write_text(txt)
    print(txt)
    print("→ results/bootstrap_ci.md")


if __name__ == "__main__":
    main()
