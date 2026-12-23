#!/usr/bin/env python3
"""count v3 数据工厂：事件切分攻坚（离散化穿越桥接）。

病理（run3-10）：count_obj（离散异色闪现）100%，count_pass（同色 mod() 连续
穿越）13-40% 且 gold=1 系统性答 2——离散事件计数满分，同一物体连续穿越的
边界切分失效。嫌疑：mod() 周期让方块右缘出屏后瞬间从左缘回来，模型眼里
"几乎一直在场"，数穿越=数边缘转移事件。

两类新数据（提示词与 v2 完全一致，保证向 v2 留验直接迁移）：
  count_gap   离散化穿越：N 次穿越各自独立窗口，间隔 0.4-0.7s 离屏，每次
              方向/速度/尺寸独立随机——从 count_obj 的"离散事件"结构桥接
              到"穿越"语义；
  count_nogap 原版 mod() 连续穿越（难例尾巴，维持压力）。

用法：.venv/bin/python3 scripts/make_count_v3.py
"""
import argparse
import json
import random
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_motion_qa_v2 import cross_xy, layer, ball_layer, render, SUFFIX, COLORS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/count_v3"
BRICKS = ROOT / "data/chain_m2/bricks"


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:5]))}…\n{r.stderr[-300:]}")
    return r


def probe_dur(p: Path) -> float:
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", str(p)]).stdout.strip())


def build_gap(rng, bg, k):
    """k 次带间隙独立穿越。"""
    layers = []
    t = 0.5
    for _ in range(k):
        dur = rng.uniform(1.6, 2.6)
        dr = rng.choice(["lr", "rl", "td", "dt"])
        sz = rng.choice([36, 48, 64])
        off = rng.randrange(36, 448 - sz - 36)
        x, y = cross_xy(dr, t, dur, sz, 448, 448, off)
        layers.append(layer(ball_layer("red", sz), x, y, t, t + dur))
        t += dur + rng.uniform(0.4, 0.7)
    return layers, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gap", type=int, default=300)
    ap.add_argument("--n-nogap", type=int, default=150)
    ap.add_argument("--holdout", type=int, default=15)
    ap.add_argument("--seed", type=int, default=111)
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
    jobs, rows = [], []

    def next_bg(need):
        nonlocal li, si
        if need > 6.0:
            b = long_pool[li % len(long_pool)]; li += 1
        else:
            b = short_pool[si % len(short_pool)]; si += 1
        return b

    # ---- count_gap ----
    for i in range(args.n_gap):
        k = rng.choice([1, 2, 3])
        layers, end = None, 0
        for _try in range(8):
            layers, end = build_gap(rng, None, k)
            if end <= 7.6:
                break
            k = max(1, k - 1) if _try > 3 else k
        bg = next_bg(min(end + 0.6, 8.0))
        dst = clips / f"cg_{i:03d}.mp4"
        jobs.append((bg, dst, layers))
        opts = [k] + rng.sample([x for x in (1, 2, 3) if x != k], 2)
        rng.shuffle(opts)
        ans = "ABC"[opts.index(k)]
        body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
        p = f"画面中红色方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}"
        rows.append({"file": f"count_v3/clips/{dst.name}", "task": "general",
                     "kind": "count_gap", "prompt": p, "answer": ans, "k": k})

    # ---- count_nogap（v1 公式，方向/尺寸随机化）----
    for i in range(args.n_nogap):
        k = rng.choice([1, 2, 3])
        sz = rng.choice([36, 48, 64])
        dr = rng.choice(["lr", "rl", "td", "dt"])
        off = rng.randrange(36, 448 - sz - 36)
        bg = next_bg(6.0)
        win = min(probe_dur(bg) - 1.0, 7.2)
        period = win / k
        x, y = cross_xy(dr, 0.5, period, sz, 448, 448, off)
        layers = [layer(ball_layer("red", sz), x, y, 0.5, 0.5 + win)]
        dst = clips / f"cn_{i:03d}.mp4"
        jobs.append((bg, dst, layers))
        opts = [k] + rng.sample([x for x in (1, 2, 3) if x != k], 2)
        rng.shuffle(opts)
        ans = "ABC"[opts.index(k)]
        body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
        p = f"画面中红色方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}"
        rows.append({"file": f"count_v3/clips/{dst.name}", "task": "general",
                     "kind": "count_nogap", "prompt": p, "answer": ans, "k": k})

    def work(j):
        bg, dst, layers = j
        if not dst.exists():
            render(bg, dst, layers)
    print(f"渲染 {len(jobs)}…")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(work, jobs))

    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    train, held = [], []
    for k, items in by.items():
        rng.shuffle(items)
        held.extend(items[:args.holdout])
        train.extend(items[args.holdout:])
    rng.shuffle(train)
    with (OUT / "manifest.jsonl").open("w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "manifest_eval.jsonl").open("w") as f:
        for r in held:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"完成：训练 {len(train)} / 留验 {len(held)}")
    print("留验:", dict(Counter(r['kind'] for r in held)),
          "| 答案分布:", dict(Counter(r['answer'] for r in train)))


if __name__ == "__main__":
    main()
