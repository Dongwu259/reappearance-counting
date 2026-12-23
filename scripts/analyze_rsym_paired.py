#!/usr/bin/env python3
"""P0-1 R-sym-paired 结果分析：总体/by-k/预测计数分布 + 配对 bootstrap。

用法：
  python3 scripts/analyze_rsym_paired.py \
      --run results/eval_realcount/peft_lora_rsym_paired \
      --ref results/eval_realcount/rsym_deploy_arm2_realv2cap50 \
      --manifest data/realcount_v1/manifest_eval.jsonl
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

B = 10000
RNG = np.random.default_rng(20261016)
OPT = re.compile(r"\(([ABC])\)\s*(\d+)\s*次")


def load(run):
    recs = [json.loads(l) for l in open(Path(run) / "records.jsonl")]
    return recs


def acc(recs):
    return sum(1 for r in recs if r["pred"] == r["gold"]) / max(1, len(recs))


def byk(recs, man):
    out = {}
    for r in recs:
        k = man[r["file"]]["k"]
        out.setdefault(k, [0, 0])
        out[k][1] += 1
        out[k][0] += r["pred"] == r["gold"]
    return {k: f"{v[0]}/{v[1]}" for k, v in sorted(out.items())}


def pred_counts(recs, man):
    """把选项字母还原成数字计数（选项顺序逐题打乱，字母不可跨题比较）。"""
    nums = Counter()
    for r in recs:
        pairs = dict(OPT.findall(man[r["file"]]["prompt"]))
        nums[pairs.get(r["pred"], "?")] += 1
    return dict(sorted(nums.items()))


def paired(run, ref):
    a = {r["file"]: int(r["pred"] == r["gold"]) for r in run}
    b = {r["file"]: int(r["pred"] == r["gold"]) for r in ref}
    common = sorted(set(a) & set(b))
    xa = np.array([a[f] for f in common], dtype=float)
    xb = np.array([b[f] for f in common], dtype=float)
    n = len(common)
    idx = RNG.integers(0, n, size=(B, n))
    d = (xa[idx] - xb[idx]).mean(axis=1)
    return {"n": n, "delta": round(float((xa - xb).mean()), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4),
                     round(float(np.percentile(d, 97.5)), 4)],
            "P(delta<=0)": round(float((d <= 0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None, help="可选 JSON 输出路径")
    args = ap.parse_args()

    man = {json.loads(l)["file"]: json.loads(l) for l in open(args.manifest)}
    run = load(args.run)
    res = {"run": args.run, "n": len(run), "acc": round(acc(run), 4),
           "by_k": byk(run, man), "pred_count_dist": pred_counts(run, man),
           "pred_letter_dist": dict(Counter(str(r["pred"]) for r in run))}
    if args.ref:
        res["ref"] = args.ref
        res["ref_acc"] = round(acc(load(args.ref)), 4)
        res["paired_vs_ref"] = paired(run, load(args.ref))
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
