#!/usr/bin/env python3
"""配对训练清单：真实窗口 + 合成回放（PEFT 实验，2026-10-18）。

R-sft 失败（仅 131 条真实样本 → 输出分布漂移）的对照配方：真实数据不删，
但混入同等数量的原训练分布样本（arm2 混合物分层抽样），让读取器在学真实域
的同时保留既有输出分布。真实行 1 份 + 回放 N 份（--ratio）。

用法：.venv/bin/python3 scripts/make_peft_mix.py --ratio 1
产物：data/peft_mix/manifest_train.jsonl（路径相对 data/，base 解析一致）
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
REAL = CD / "data/realcount_v1/manifest_train.jsonl"
POOL = CD / "data/tc_train/manifest_arm2_mix.jsonl"
OUT = CD / "data/peft_mix/manifest_train.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=int, default=1, help="每条真实样本配 N 条回放")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seq", type=int, default=8000,
                    help="实际序列上限（实测 + 虚拟行）；MPS sdpa 反向在 seq>8757 崩")
    ap.add_argument("--seq-cache", default="/tmp/seq_measure2.json",
                    help="processor 实测序列长度缓存（make_peft_mix 之外生成的 JSON）")
    args = ap.parse_args()

    real = [json.loads(l) for l in open(REAL)]
    pool = [json.loads(l) for l in open(POOL)]
    seqs = {}
    if Path(args.seq_cache).exists():
        seqs = {o["file"]: o["seq"] for o in json.load(open(args.seq_cache)) if "seq" in o}
    kept, dropped = [], []
    for r in real:
        dur = r.get("dur_s") or 10.0
        V = max(1, min(8, round(dur / 4.0)))  # extend_inputs 的虚拟行数
        seq = seqs.get(r["file"])
        est = (seq + V * 196) if seq is not None else None
        if est is None or est <= args.max_seq:
            kept.append(r)
        else:
            dropped.append({"file": r["file"], "seq": est, "class": r.get("class")})
    n_replay = len(kept) * args.ratio
    print(f"真实可用 {len(kept)}/{len(real)}（dropped {len(dropped)} 条超预算）")
    if dropped:
        print("  超预算示例:", [(Path(d["file"]).name, d["seq"]) for d in dropped[:3]])

    groups = defaultdict(list)
    for r in pool:
        groups[(r.get("task"), r.get("kind"))].append(r)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    total = len(pool)
    rng = random.Random(args.seed)
    quota, frac = {}, []
    for k in keys:
        q = len(groups[k]) / total * n_replay
        quota[k] = int(q)
        frac.append((q - int(q), k))
    short = n_replay - sum(quota.values())
    for _, k in sorted(frac, reverse=True)[:short]:
        quota[k] += 1
    replay = []
    for k in keys:
        replay += rng.sample(groups[k], min(quota[k], len(groups[k])))
    rng.shuffle(replay)

    mix = kept + replay
    rng.shuffle(mix)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 超预算行留档（供消融/长序列专项训练参考）
    (OUT.parent / "dropped_over_budget.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dropped))

    print(f"真实 {len(kept)} + 回放 {len(replay)} = {len(mix)} 行 → {OUT.relative_to(CD)}")
    print("回放构成:", Counter((r.get('task'), r.get('kind')) for r in replay).most_common())
    print("总构成:", Counter(r.get('kind') for r in mix).most_common(8))


if __name__ == "__main__":
    main()
