#!/usr/bin/env python3
"""count v4 数据工厂：episode 定位 GT + k 严格平衡（实验 A 修正设计）。

相对 v3 的三处升级（设计依据 results/A_diag_report.md）：
  1. episode GT 构造即知：每次穿越的 [start,end] 写入 manifest（arm0 定位辅助
     监督 + arm1 事件 token 监督的数据基础）；
  2. k 严格平衡：v3 的 rng.choice 虽均匀，但 k=3 调度超 7.6s 会被降档
     （k 分布 1:126/2:217/3:77 的根因）——v4 按收缩单次时长保 k，训练/留验
     全部 (kind × k) 等额；留验 6 组 × 10 = 60（k 平衡后常数基线=33%）；
  3. 附定位辅助行（kind=count_loc，仅训练集）：同一 clip 的第二问
     "每次穿越的起止时间"，答案 JSON 数组——arm0 数据对照臂用。

视觉配方与 v3 逐参数一致（同砖库/同方块/同 prompt），保证 run11/T1 等旧
检查点可直接迁移评测。GT 复核：渲染后用 A 诊断的形状判据检测器
（99.7% 验证）复核留验集 episode 数 == k。

用法：.venv/bin/python3 scripts/make_count_v4.py [--validate]
"""
import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_motion_qa_v2 import cross_xy, layer, ball_layer, render, SUFFIX  # noqa: E402
from make_count_v3 import probe_dur, sh  # noqa: E402

OUT = ROOT / "data/count_v4"
BRICKS = ROOT / "data/chain_m2/bricks"

LOC_PROMPT = ("红色方块每次完整穿过画面的起止时间分别是多少秒？"
              "只输出 JSON 数组，例如一次穿越从第1.0秒到第3.0秒输出 [[1.0, 3.0]]。")


def cross_xy_mod(dr, ts, period, sz, off):
    """v1 式真 mod() 连续回绕（v2 cross_xy 是线性出屏即永别——count_v3 的
    nogap 与 v2 的 count_pass 标签与画面不符的根因，2026-10-10 发现）。"""
    span = f"(W+{2 * sz})"
    prog = f"mod(t-{ts:.2f},{period:.2f})/{period:.2f}"
    lr_x = f"'-{sz}+{span}*{prog}'"
    rl_x = f"'(W+{sz})-{span}*{prog}'"
    span_y = f"(H+{2 * sz})"
    td_y = f"'-{sz}+{span_y}*{prog}'"
    dt_y = f"'(H+{sz})-{span_y}*{prog}'"
    return {"lr": (lr_x, f"{off}"), "rl": (rl_x, f"{off}"),
            "td": (f"{off}", td_y), "dt": (f"{off}", dt_y)}[dr]


def build_gap_sched(rng, k):
    """k 次带间隙独立穿越，返回 (layers, episodes, 总时长)。单次时长按 k 收缩
    保证总长 ≤7.6s（v3 靠降档 k 导致不平衡的修正）。"""
    max_total = 7.6
    lo, hi = 1.6, 2.6
    hi = min(hi, (max_total - 0.5 - k * 0.55) / k)
    if hi < lo:
        hi = lo
    layers, episodes = [], []
    t = 0.5
    for _ in range(k):
        dur = rng.uniform(lo, hi)
        dr = rng.choice(["lr", "rl", "td", "dt"])
        sz = rng.choice([36, 48, 64])
        off = rng.randrange(36, 448 - sz - 36)
        x, y = cross_xy(dr, t, dur, sz, 448, 448, off)
        layers.append(layer(ball_layer("red", sz), x, y, t, t + dur))
        episodes.append((round(t, 3), round(t + dur, 3)))
        t += dur + rng.uniform(0.4, 0.7)
    return layers, episodes, t


def mcq_prompt(k, rng):
    opts = [k] + rng.sample([x for x in (1, 2, 3) if x != k], 2)
    rng.shuffle(opts)
    ans = "ABC"[opts.index(k)]
    body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
    return f"画面中红色方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}", ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gap-per-k", type=int, default=100)   # 训练 90 + 留验 10
    ap.add_argument("--n-nogap-per-k", type=int, default=60)
    ap.add_argument("--holdout-per-group", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--validate", action="store_true", help="留验集检测器复核")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    bgs = sorted(BRICKS.glob("*.mp4"))
    durs = {b: probe_dur(b) for b in bgs}
    long_pool = [b for b in bgs if durs[b] >= 7.5]
    short_pool = [b for b in bgs if durs[b] >= 5.0]
    rng.shuffle(long_pool)
    rng.shuffle(short_pool)
    li = si = 0

    def next_bg(need):
        nonlocal li, si
        if need > 6.0:
            b = long_pool[li % len(long_pool)]; li += 1
        else:
            b = short_pool[si % len(short_pool)]; si += 1
        return b

    jobs, rows = [], []
    # ---- gap：k 平衡 ----
    for k in (1, 2, 3):
        for i in range(args.n_gap_per_k):
            layers, episodes, end = build_gap_sched(rng, k)
            bg = next_bg(min(end + 0.6, 8.0))
            dst = clips / f"cg4_k{k}_{i:03d}.mp4"
            jobs.append((bg, dst, layers))
            p, ans = mcq_prompt(k, rng)
            rows.append({"file": f"count_v4/clips/{dst.name}", "task": "general",
                         "kind": "count_gap", "prompt": p, "answer": ans, "k": k,
                         "episodes": episodes})
    # ---- nogap：k 平衡（v1 式真 mod() 连续回绕，episode=周期区间）----
    for k in (1, 2, 3):
        for i in range(args.n_nogap_per_k):
            sz = rng.choice([36, 48, 64])
            dr = rng.choice(["lr", "rl", "td", "dt"])
            off = rng.randrange(36, 448 - sz - 36)
            bg = next_bg(6.0)
            win = min(probe_dur(bg) - 1.0, 7.2)
            period = win / k
            x, y = cross_xy_mod(dr, 0.5, period, sz, off)
            layers = [layer(ball_layer("red", sz), x, y, 0.5, 0.5 + win)]
            dst = clips / f"cn4_k{k}_{i:03d}.mp4"
            jobs.append((bg, dst, layers))
            episodes = [(round(0.5 + j * period, 3), round(0.5 + (j + 1) * period, 3))
                        for j in range(k)]
            p, ans = mcq_prompt(k, rng)
            rows.append({"file": f"count_v4/clips/{dst.name}", "task": "general",
                         "kind": "count_nogap", "prompt": p, "answer": ans, "k": k,
                         "episodes": episodes, "dr": dr})

    print(f"渲染 {len(jobs)}…")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda j: j[1].exists() or render(j[0], j[1], j[2]), jobs))

    # ---- 分割：6 组 (kind×k) 各留 holdout ----
    by = {}
    for r in rows:
        by.setdefault((r["kind"], r["k"]), []).append(r)
    train, held = [], []
    for key, items in sorted(by.items()):
        rng.shuffle(items)
        held.extend(items[:args.holdout_per_group])
        train.extend(items[args.holdout_per_group:])
    rng.shuffle(train)

    def dump(name, rs):
        with (OUT / name).open("w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump("manifest_eval.jsonl", held)
    dump("manifest.jsonl", train)
    # arm0 定位辅助行：训练集每 clip 一行（同 clip 第二问）
    loc_rows = [{"file": r["file"], "task": "general", "kind": "count_loc",
                 "prompt": LOC_PROMPT,
                 "answer": json.dumps(r["episodes"], ensure_ascii=False),
                 "k": r["k"], "episodes": r["episodes"]} for r in train]
    rng.shuffle(loc_rows)
    dump("manifest_loc.jsonl", loc_rows)

    print(f"训练 {len(train)} / 留验 {len(held)} / 定位辅助行 {len(loc_rows)}")
    print("留验组分布:", dict(Counter((r['kind'], r['k']) for r in held)))
    print("训练答案分布:", dict(Counter(r['answer'] for r in train)))

    if args.validate:
        sys.path.insert(0, str(ROOT / "scripts"))
        from probe_count_tokens import presence_from_clip, episodes as count_eps
        bad = 0
        for r in held:
            _, pres, _ = presence_from_clip(str(ROOT / "data" / r["file"]))
            got = count_eps(pres)
            if got != r["k"]:
                bad += 1
                print(f"  [复核不符] {r['file']}: 检测 {got} vs k={r['k']}")
        print(f"检测器复核：{len(held)-bad}/{len(held)} 一致（形状判据，A 诊断 99.7% 验证过）")


if __name__ == "__main__":
    main()
