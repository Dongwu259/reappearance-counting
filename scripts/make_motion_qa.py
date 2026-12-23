#!/usr/bin/env python3
"""时序 QA 数据工厂：自然背景 + 程序化运动的合成物体 → 精确真值选择题。

设计动机（解冻 run1 结论）：片段级精细理解的瓶颈是时序问答数据量。本工厂用
ffmpeg overlay 表达式在真实素材背景上驱动彩色方块做已知运动，四类题真值由
构造即知，可无限扩产：
  direction  方块穿越方向（4 向，3 选 1）
  speed      两色方块竞速（谁更快）
  order      两方块先后穿越（谁先）
  count      方块穿越次数（1/2/3 次）

背景复用链工厂砖块库（448²@24 无声）；产物带静音轨。输出：
  data/motion_qa/clips/*.mp4 + manifest.jsonl（训练，task=general 行）
  data/motion_qa/manifest_eval.jsonl（每类扣 15 题留验）

用法：.venv/bin/python3 scripts/make_motion_qa.py
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/motion_qa"
BRICKS = ROOT / "data/chain_m2/bricks"
SUFFIX = "\nAnswer with the option's letter (A, B, or C) only. 只输出选项字母。"
COLORS = [("red", "红色"), ("blue", "蓝色"), ("green", "绿色"), ("yellow", "黄色")]
DIRS = [("lr", "从左到右"), ("rl", "从右到左"), ("td", "从上到下"), ("dt", "从下到上")]
SZ = 48  # 方块边长


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:5]))}…\n{r.stderr[-400:]}")
    return r


def probe_dur(p: Path) -> float:
    return float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "csv=p=0", str(p)]).stdout.strip())


def cross_expr(dr: str, ts: float, dur: float, size: int = SZ) -> tuple[str, str]:
    """一次穿越的 x/y 表达式（线性，出屏起止）。"""
    if dr == "lr":
        return (f"'-60+(W+{60+size})*(t-{ts:.2f})/{dur:.2f}'", f"'(H-{size})/2'")
    if dr == "rl":
        return (f"'(W+60)-((W+{120+size})*(t-{ts:.2f})/{dur:.2f})'", f"'(H-{size})/2'")
    if dr == "td":
        return (f"'(W-{size})/2'", f"'-60+(H+{60+size})*(t-{ts:.2f})/{dur:.2f}'")
    return (f"'(W-{size})/2'", f"'(H+60)-((H+{120+size})*(t-{ts:.2f})/{dur:.2f})'")


def render(bg: Path, dst: Path, balls: list[dict]):
    """balls: [{color, dr/period 或 dur, ts, te, count}] → 单/双方块合成。
    每球: ts te 定窗口；dur 定单次穿越时长；count>1 时按周期重复。"""
    inputs = ["-i", str(bg)]
    filters = []
    cur = "[0:v]"
    for i, b in enumerate(balls):
        inputs += ["-f", "lavfi", "-i", f"color=c={b['color']}:s={SZ}x{SZ},format=rgba"]
        if b.get("count", 1) > 1:
            period = (b["te"] - b["ts"]) / b["count"]
            x = (f"'-60+(W+{60+SZ})*mod(t-{b['ts']:.2f},{period:.2f})/{period:.2f}'")
            y = f"'(H-{SZ})/2'"
        else:
            x, y = cross_expr(b["dr"], b["ts"], b["dur"])
        nxt = f"[v{i}]"
        filters.append(
            f"{cur}[{i + 1}:v]overlay=x={x}:y={y}:shortest=1:"
            f"enable='between(t,{b['ts']:.2f},{b['te']:.2f})'{nxt}")
        cur = nxt
    filters.append(f"{cur}format=yuv420p[vout]")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
           "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
           "-filter_complex", ";".join(filters),
           "-map", "[vout]", "-map", f"{len(balls) + 1}:a", "-shortest",
           "-c:v", "libx264", "-preset", "fast", "-crf", "20",
           "-c:a", "aac", "-ar", "16000", str(dst)]
    sh(cmd)


def mc(prompt: str, truth: str, distractors: list[str], rng: random.Random):
    opts = [truth] + distractors
    rng.shuffle(opts)
    ans = "ABC"[opts.index(truth)]
    body = "\n".join(f"({'ABC'[i]}) {o}" for i, o in enumerate(opts))
    return f"{prompt}\nOptions:\n{body}{SUFFIX}", ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-task", type=int, default=200)
    ap.add_argument("--holdout", type=int, default=15)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    bgs = sorted(BRICKS.glob("*.mp4"))
    bg_pool = [b for b in bgs if probe_dur(b) >= 7.0]
    bg_short = [b for b in bgs if probe_dur(b) >= 4.0]
    print(f"背景池：长(≥7s) {len(bg_pool)} / 短(≥4s) {len(bg_short)}")
    rng.shuffle(bg_pool)
    rng.shuffle(bg_short)
    bi_long = bi_short = 0

    rows = []

    def next_bg(long: bool) -> Path:
        nonlocal bi_long, bi_short
        if long:
            b = bg_pool[bi_long % len(bg_pool)]; bi_long += 1
        else:
            b = bg_short[bi_short % len(bg_short)]; bi_short += 1
        return b

    # ---- direction ----
    for i in range(args.n_per_task):
        dr_key, dr_zh = DIRS[rng.randrange(4)]
        c_en, c_zh = COLORS[rng.randrange(4)]
        bg = next_bg(long=False)
        dur_bg = probe_dur(bg)
        ts = 0.5
        dur = min(2.5, dur_bg - 1.5)
        dst = clips / f"mq_dir_{i:03d}.mp4"
        render(bg, dst, [{"color": c_en, "dr": dr_key, "ts": ts,
                          "te": ts + dur, "dur": dur}])
        dis = rng.sample([zh for k, zh in DIRS if k != dr_key], 2)
        p, a = mc(f"画面中{c_zh}方块向哪个方向移动？", dr_zh, dis, rng)
        rows.append({"file": f"motion_qa/clips/{dst.name}", "task": "general",
                     "kind": "direction", "prompt": p, "answer": a})

    # ---- speed ----
    for i in range(args.n_per_task):
        (c1, z1), (c2, z2) = rng.sample(COLORS, 2)
        if rng.random() < 0.5:
            c1, z1, c2, z2 = c2, z2, c1, z1
        fast, zf, slow, zs = c1, z1, c2, z2
        bg = next_bg(long=False)
        dur_bg = probe_dur(bg)
        d_fast = rng.uniform(1.6, 2.4)
        d_slow = min(d_fast * rng.uniform(2.2, 3.0), dur_bg - 1.2)
        dst = clips / f"mq_spd_{i:03d}.mp4"
        render(bg, dst, [
            {"color": fast, "dr": "lr", "ts": 0.5, "te": 0.5 + d_fast, "dur": d_fast},
            {"color": slow, "dr": "lr", "ts": 0.5, "te": 0.5 + d_slow, "dur": d_slow}])
        p, a = mc(f"画面中{zf}方块和{zs}方块同时出发穿越画面，哪个移动速度更快？",
                  zf, [zs, "两个一样快"], rng)
        rows.append({"file": f"motion_qa/clips/{dst.name}", "task": "general",
                     "kind": "speed", "prompt": p, "answer": a})

    # ---- order ----
    for i in range(args.n_per_task):
        (c1, z1), (c2, z2) = rng.sample(COLORS, 2)
        bg = next_bg(long=True)
        dur_bg = probe_dur(bg)
        d = 2.0
        ts1 = rng.uniform(0.5, 1.5)
        ts2 = rng.uniform(ts1 + d + 1.5, max(ts1 + d + 1.6, dur_bg - d - 0.5))
        first = c1 if ts1 < ts2 else c2
        zf = z1 if first == c1 else z2
        zs = z2 if first == c1 else z1
        dst = clips / f"mq_ord_{i:03d}.mp4"
        render(bg, dst, [
            {"color": c1, "dr": rng.choice(["lr", "td"]), "ts": ts1, "te": ts1 + d, "dur": d},
            {"color": c2, "dr": rng.choice(["rl", "dt"]), "ts": ts2, "te": ts2 + d, "dur": d}])
        p, a = mc(f"画面中{z1}方块和{z2}方块都各穿过了一次画面，哪个先穿过？",
                  zf, [zs, "同时穿过"], rng)
        rows.append({"file": f"motion_qa/clips/{dst.name}", "task": "general",
                     "kind": "order", "prompt": p, "answer": a})

    # ---- count ----
    for i in range(args.n_per_task):
        c_en, c_zh = COLORS[rng.randrange(4)]
        k = rng.choice([1, 2, 3])
        bg = next_bg(long=False)
        dur_bg = probe_dur(bg)
        win = min(dur_bg - 1.0, 6.0)
        dst = clips / f"mq_cnt_{i:03d}.mp4"
        render(bg, dst, [{"color": c_en, "dr": "lr", "ts": 0.5, "te": 0.5 + win,
                          "dur": win, "count": k}])
        dis = rng.sample([x for x in (1, 2, 3) if x != k], 2)
        opts = [k] + dis
        rng.shuffle(opts)
        ans = "ABC"[opts.index(k)]
        body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
        p = (f"画面中{c_zh}方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}")
        rows.append({"file": f"motion_qa/clips/{dst.name}", "task": "general",
                     "kind": "count", "prompt": p, "answer": ans})

    # 训练/留验切分（每类扣 holdout）
    from collections import defaultdict
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    train, held = [], []
    for k, items in by_kind.items():
        rng.shuffle(items)
        held.extend(items[:args.holdout])
        train.extend(items[args.holdout:])
    with (OUT / "manifest.jsonl").open("w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "manifest_eval.jsonl").open("w") as f:
        for r in held:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"完成：训练 {len(train)} / 留验 {len(held)}")
    print("训练答案分布:", dict(Counter(r["answer"] for r in train)))


if __name__ == "__main__":
    main()
