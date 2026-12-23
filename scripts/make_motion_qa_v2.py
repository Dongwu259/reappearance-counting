#!/usr/bin/env python3
"""时序 QA 数据工厂 v2：direction/count 攻坚版。

v1 诊断结论（run2）：direction 训练 75% / 留验 33% —— 185 个样本被解冻层
按"样本"记忆而非学概念；且概念覆盖只平面 4 向，而 TempCompass direction
维度实际考 towards/away（景深）、clockwise/counterclockwise（旋转）、自然语
境升降。v2 针对性升级：

  direction_8dir  8 向平移：随机 ts(0.5-2.5s)/轨迹偏移/尺寸(36-64)/时长
                  (1.6-3.2s)，50% 概率加异色干扰物（考颜色绑定）
  direction_depth 景深轴：方块 8 级尺寸渐变（靠近=变大/远离=变小），
                  对齐 TC "towards/away from the camera"
  direction_rot   旋转方向：标记块+rotate 滤镜真实旋转，顺/逆时针，
                  对齐 TC "clockwise/counterclockwise"
  count_pass      穿越计数 v1 修正版：周期≥1.8s、方向/偏移/尺寸随机
  count_obj       出现计数：N 个异色方块先后静态闪现，考时序累积
  speed/order     v1 保持版 + 提问措辞变体（问更慢/颜色乱序）

direction 族中英双语提示（50/50），直接建立 TC 英文词汇映射。
产物：data/motion_qa_v2/clips/*.mp4 + manifest.jsonl / manifest_eval.jsonl

用法：.venv/bin/python3 scripts/make_motion_qa_v2.py [--n-dir8 300 ...]
"""
import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/motion_qa_v2"
BRICKS = ROOT / "data/chain_m2/bricks"
SUFFIX = "\nAnswer with the option's letter (A, B, or C) only. 只输出选项字母。"
COLORS = [("red", "红色"), ("blue", "蓝色"), ("green", "绿色"), ("yellow", "黄色")]
COLOR_EN = {"red": "red", "blue": "blue", "green": "green", "yellow": "yellow"}

# 8 向：(key, 中文, 英文)。平移 x/y 表达式按 key 分派。
DIRS8 = {
    "lr": ("从左到右", "from left to right"),
    "rl": ("从右到左", "from right to left"),
    "td": ("从上到下", "from top to bottom"),
    "dt": ("从下到上", "from bottom to top"),
    "ur": ("从左下到右上", "from the bottom left to the top right"),
    "dl": ("从右上到左下", "from the top right to the bottom left"),
    "dr": ("从左上到右下", "from the top left to the bottom right"),
    "ul": ("从右下到左上", "from the bottom right to the top left"),
}
GROW_SIZES = [16, 24, 36, 54, 80, 120, 180, 270]  # 靠近镜头的 8 级尺寸


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:6]))}…\n{r.stderr[-400:]}")
    return r


_DUR_CACHE = {}


def probe_dur(p: Path) -> float:
    if p not in _DUR_CACHE:
        _DUR_CACHE[p] = float(sh(["ffprobe", "-v", "error", "-show_entries",
                                  "format=duration", "-of", "csv=p=0", str(p)]).stdout.strip())
    return _DUR_CACHE[p]


def cross_xy(dr: str, ts: float, dur: float, size: int, W: int, H: int,
             off: int | None) -> tuple[str, str]:
    """8 向穿越的 x/y 表达式。水平向带随机纵向偏移 off，垂直向带随机横向偏移。"""
    span_x, span_y = f"(W+{2 * size})", f"(H+{2 * size})"
    prog = f"(t-{ts:.2f})/{dur:.2f}"
    lr_x = f"'-{size}+{span_x}*{prog}'"
    rl_x = f"'(W+{size})-{span_x}*{prog}'"
    td_y = f"'-{size}+{span_y}*{prog}'"
    dt_y = f"'(H+{size})-{span_y}*{prog}'"
    if dr == "lr":
        return lr_x, f"{off}"
    if dr == "rl":
        return rl_x, f"{off}"
    if dr == "td":
        return f"{off}", td_y
    if dr == "dt":
        return f"{off}", dt_y
    if dr == "ur":    # 左下 → 右上
        return lr_x, dt_y
    if dr == "dl":    # 右上 → 左下
        return rl_x, td_y
    if dr == "dr":    # 左上 → 右下
        return lr_x, td_y
    return rl_x, dt_y  # ul: 右下 → 左上


def layer(src: str, x, y, ts: float, te: float) -> dict:
    """一个 overlay 层：src 为 lavfi 滤镜串（含 color 源+前置处理）。"""
    return {"src": src, "x": x, "y": y, "ts": ts, "te": te}


def ball_layer(color: str, size: int) -> str:
    return f"color=c={color}:s={size}x{size},format=rgba"


def render(bg: Path, dst: Path, layers: list[dict]):
    inputs = ["-i", str(bg)]
    filters = []
    cur = "[0:v]"
    for i, lay in enumerate(layers):
        inputs += ["-f", "lavfi", "-i", lay["src"]]
        nxt = f"[v{i}]"
        filters.append(
            f"{cur}[{i + 1}:v]overlay=x={lay['x']}:y={lay['y']}:shortest=1:"
            f"enable='between(t,{lay['ts']:.2f},{lay['te']:.2f})'{nxt}")
        cur = nxt
    filters.append(f"{cur}format=yuv420p[vout]")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
           "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
           "-filter_complex", ";".join(filters),
           "-map", "[vout]", "-map", f"{len(layers) + 1}:a", "-shortest",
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
    ap.add_argument("--n-dir8", type=int, default=300)
    ap.add_argument("--n-depth", type=int, default=160)
    ap.add_argument("--n-rot", type=int, default=160)
    ap.add_argument("--n-cntpass", type=int, default=200)
    ap.add_argument("--n-cntobj", type=int, default=200)
    ap.add_argument("--n-speed", type=int, default=200)
    ap.add_argument("--n-order", type=int, default=200)
    ap.add_argument("--holdout", type=int, default=15)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    bgs = sorted(BRICKS.glob("*.mp4"))
    durs = {b: probe_dur(b) for b in bgs}
    bg_pool = [b for b in bgs if durs[b] >= 5.0]
    bg_long = [b for b in bgs if durs[b] >= 7.0]
    print(f"背景池：短(≥5s) {len(bg_pool)} / 长(≥7s) {len(bg_long)}")
    rng.shuffle(bg_pool)
    rng.shuffle(bg_long)
    bi = {"s": 0, "l": 0}

    def next_bg(need: float) -> Path:
        pool = bg_long if need > 5.5 else bg_pool
        key = "l" if pool is bg_long else "s"
        b = pool[bi[key] % len(pool)]
        bi[key] += 1
        return b

    def size() -> int:
        return rng.choice([36, 48, 64])

    def margin(off_hi):
        return rng.randrange(36, max(37, off_hi))

    jobs = []       # (dst, bg, layers)
    rows = []

    # ---- direction_8dir：8 向平移 + 随机化 + 干扰物 + 双语 ----
    for i in range(args.n_dir8):
        dr = rng.choice(list(DIRS8))
        zh, en = DIRS8[dr]
        color, czh = COLORS[rng.randrange(4)]
        sz = size()
        bg = next_bg(5.0)
        W = H = 448
        ts = rng.uniform(0.5, 2.5)
        dur = min(rng.uniform(1.6, 3.2), probe_dur(bg) - ts - 0.4)
        vertical = dr in ("td", "dt")
        off = margin(H - sz - 36) if vertical else margin(W - sz - 36)
        x, y = cross_xy(dr, ts, dur, sz, W, H, off)
        layers = [layer(ball_layer(color, sz), x, y, ts, ts + dur)]
        # 50% 概率加异色干扰物（方向不同，考颜色绑定）
        if rng.random() < 0.5:
            dr2 = rng.choice([d for d in DIRS8 if d != dr])
            c2 = rng.choice([c for c, _ in COLORS if c != color])
            off2 = margin(H - sz - 36) if dr2 in ("td", "dt") else margin(W - sz - 36)
            x2, y2 = cross_xy(dr2, ts, dur, sz, W, H, off2)
            layers.append(layer(ball_layer(c2, sz), x2, y2, ts, ts + dur))
        if rng.random() < 0.5:
            p, a = mc(f"In which direction is the {COLOR_EN[color]} square moving?",
                      en, rng.sample([v[1] for k, v in DIRS8.items() if k != dr], 2), rng)
        else:
            p, a = mc(f"画面中{czh}方块向哪个方向移动？",
                      zh, rng.sample([v[0] for k, v in DIRS8.items() if k != dr], 2), rng)
        dst = clips / f"mq2_dir8_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "direction_8dir", "prompt": p, "answer": a})

    # ---- direction_depth：景深轴（分级尺寸渐变） ----
    for i in range(args.n_depth):
        towards = rng.random() < 0.5
        color, czh = COLORS[rng.randrange(4)]
        bg = next_bg(5.0)
        ts = rng.uniform(0.5, 1.5)
        dur = min(rng.uniform(2.8, 4.0), probe_dur(bg) - ts - 0.4)
        step = dur / len(GROW_SIZES)
        cx = rng.randrange(160, 448 - 160)
        cy = rng.randrange(160, 448 - 160)
        sizes = GROW_SIZES if towards else list(reversed(GROW_SIZES))
        layers = [layer(ball_layer(color, s), cx - s // 2, cy - s // 2,
                        ts + k * step, ts + (k + 1) * step)
                  for k, s in enumerate(sizes)]
        t_zh = "不断靠近镜头（越来越大）" if towards else "不断远离镜头（越来越小）"
        d_zh = "不断远离镜头（越来越小）" if towards else "不断靠近镜头（越来越大）"
        third = rng.choice(["静止不动", "从左到右移动", "绕自身旋转"])
        if rng.random() < 0.5:
            t_en = "towards the camera (getting bigger)" if towards else \
                   "away from the camera (getting smaller)"
            d_en = "away from the camera (getting smaller)" if towards else \
                   "towards the camera (getting bigger)"
            p, a = mc(f"How is the {COLOR_EN[color]} square moving in the video?",
                      t_en, [d_en, rng.choice(["staying still", "moving from left to right",
                                               "spinning in place"])], rng)
        else:
            p, a = mc(f"画面中的{czh}方块在做什么运动？", t_zh, [d_zh, third], rng)
        dst = clips / f"mq2_dep_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "direction_depth", "prompt": p, "answer": a})

    # ---- direction_rot：旋转方向（标记块 + rotate 滤镜） ----
    for i in range(args.n_rot):
        cw = rng.random() < 0.5
        color, czh = COLORS[rng.randrange(4)]
        marker = "white" if color == "yellow" else "yellow"
        bg = next_bg(5.0)
        ts = rng.uniform(0.5, 1.5)
        dur = min(rng.uniform(2.6, 3.8), probe_dur(bg) - ts - 0.4)
        omega = rng.uniform(0.8, 1.5)
        # 实测铁证（正确约定 atan2(Δy,Δx)，含 ±180 回卷展开）：ffmpeg rotate
        # 正角=视觉顺时针。早前"正角=逆时针"的结论是测量脚本 atan2 参数写反所致。
        ang = omega if cw else -omega
        cx = rng.randrange(120, 448 - 120)
        cy = rng.randrange(120, 448 - 120)
        src = (f"color=c={color}:s=64x64,drawbox=x=38:y=38:w=22:h=22:"
               f"c={marker}:t=fill,format=rgba,rotate=a='{ang:.3f}*t':"
               f"ow=92:oh=92:c=black@0.0")
        layers = [layer(src, cx - 46, cy - 46, ts, ts + dur)]
        if rng.random() < 0.5:
            t_en = "clockwise" if cw else "counterclockwise"
            d_en = "counterclockwise" if cw else "clockwise"
            p, a = mc(f"How is the {COLOR_EN[color]} square spinning in the video?",
                      t_en, [d_en, rng.choice(["staying still", "moving up and down",
                                               "growing bigger"])], rng)
        else:
            t_zh = "顺时针旋转" if cw else "逆时针旋转"
            d_zh = "逆时针旋转" if cw else "顺时针旋转"
            p, a = mc(f"画面中的{czh}方块是如何转动的？",
                      t_zh, [d_zh, rng.choice(["静止不动", "上下移动", "靠近镜头"])], rng)
        dst = clips / f"mq2_rot_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "direction_rot", "prompt": p, "answer": a})

    # ---- count_pass：穿越计数（修正版） ----
    for i in range(args.n_cntpass):
        color, czh = COLORS[rng.randrange(4)]
        k = rng.choice([1, 2, 3])
        sz = size()
        bg = next_bg(5.0)
        dur_bg = probe_dur(bg)
        win = min(dur_bg - 1.0, 7.2)
        dr = rng.choice(["lr", "rl", "td", "dt"])
        vertical = dr in ("td", "dt")
        off = margin(448 - sz - 36)
        period = win / k
        layers = [layer(ball_layer(color, sz),
                        *cross_xy(dr, 0.5, period, sz, 448, 448, off),
                        0.5, 0.5 + win)]
        dis = rng.sample([x for x in (1, 2, 3) if x != k], 2)
        opts = [k] + dis
        rng.shuffle(opts)
        ans = "ABC"[opts.index(k)]
        body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
        p = f"画面中{czh}方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}"
        dst = clips / f"mq2_cnt_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "count_pass", "prompt": p, "answer": ans})

    # ---- count_obj：出现计数（时序累积） ----
    for i in range(args.n_cntobj):
        n = rng.choice([1, 2, 3])
        cols = rng.sample(COLORS, n)
        bg = next_bg(5.0)
        dur_bg = probe_dur(bg)
        layers = []
        t = rng.uniform(0.5, 1.2)
        for c, _ in cols:
            flash = rng.uniform(1.0, 1.4)
            sz = size()
            layers.append(layer(ball_layer(c, sz),
                                rng.randrange(30, 448 - sz - 30),
                                rng.randrange(30, 448 - sz - 30), t, t + flash))
            t += flash + rng.uniform(0.3, 0.8)
        if t + 0.4 > dur_bg:  # 超长背景兜底：压缩闪现窗口重排
            t0, layers = 0.5, []
            unit = (dur_bg - 1.0) / n
            for c, _ in cols:
                sz = size()
                layers.append(layer(ball_layer(c, sz),
                                    rng.randrange(30, 448 - sz - 30),
                                    rng.randrange(30, 448 - sz - 30),
                                    t0, t0 + unit - 0.3))
                t0 += unit
        dis = rng.sample([x for x in (1, 2, 3) if x != n], 2)
        opts = [n] + dis
        rng.shuffle(opts)
        ans = "ABC"[opts.index(n)]
        body = "\n".join(f"({'ABC'[j]}) {o} 个" for j, o in enumerate(opts))
        p = f"视频中先后出现了几个不同的彩色方块？\nOptions:\n{body}{SUFFIX}"
        dst = clips / f"mq2_cno_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "count_obj", "prompt": p, "answer": ans})

    # ---- speed：竞速（v1 保持 + 措辞变体） ----
    for i in range(args.n_speed):
        (c1, z1), (c2, z2) = rng.sample(COLORS, 2)
        bg = next_bg(5.0)
        dur_bg = probe_dur(bg)
        sz = size()
        dr = rng.choice(["lr", "rl", "td", "dt"])
        vertical = dr in ("td", "dt")
        off = margin(448 - sz - 36)
        d_fast = rng.uniform(1.6, 2.4)
        d_slow = min(d_fast * rng.uniform(1.6, 3.0), dur_bg - 1.5)
        xf, yf = cross_xy(dr, 0.5, d_fast, sz, 448, 448, off)
        xs, ys = cross_xy(dr, 0.5, d_slow, sz, 448, 448, off)
        layers = [layer(ball_layer(c1, sz), xf, yf, 0.5, 0.5 + d_fast),
                  layer(ball_layer(c2, sz), xs, ys, 0.5, 0.5 + d_slow)]
        if rng.random() < 0.5:
            p, a = mc(f"画面中{z1}方块和{z2}方块同时出发穿越画面，哪个移动速度更快？",
                      z1, [z2, "两个一样快"], rng)
        else:
            p, a = mc(f"{z1}方块与{z2}方块同时出发，哪个移动得更慢？",
                      z2, [z1, "两个一样慢"], rng)
        dst = clips / f"mq2_spd_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "speed", "prompt": p, "answer": a})

    # ---- order：先后（v1 保持 + 方向随机） ----
    for i in range(args.n_order):
        (c1, z1), (c2, z2) = rng.sample(COLORS, 2)
        bg = next_bg(7.5)
        dur_bg = probe_dur(bg)
        sz = size()
        d = rng.uniform(1.8, 2.4)
        ts1 = rng.uniform(0.5, 1.5)
        ts2 = rng.uniform(ts1 + d + 1.2, max(ts1 + d + 1.3, dur_bg - d - 0.5))
        off1 = margin(448 - sz - 36)
        off2 = margin(448 - sz - 36)
        x1, y1 = cross_xy(rng.choice(list(DIRS8)), ts1, d, sz, 448, 448, off1)
        x2, y2 = cross_xy(rng.choice(list(DIRS8)), ts2, d, sz, 448, 448, off2)
        layers = [layer(ball_layer(c1, sz), x1, y1, ts1, ts1 + d),
                  layer(ball_layer(c2, sz), x2, y2, ts2, ts2 + d)]
        zf = z1 if ts1 < ts2 else z2
        zs = z2 if ts1 < ts2 else z1
        p, a = mc(f"画面中{z1}方块和{z2}方块都各穿过了一次画面，哪个先穿过？",
                  zf, [zs, "同时穿过"], rng)
        dst = clips / f"mq2_ord_{i:03d}.mp4"
        jobs.append((dst, bg, layers))
        rows.append({"file": f"motion_qa_v2/clips/{dst.name}", "task": "general",
                     "kind": "order", "prompt": p, "answer": a})

    # ---- 并行渲染 ----
    def work(j):
        dst, bg, layers = j
        if not dst.exists():
            render(bg, dst, layers)
        return dst.name

    print(f"渲染 {len(jobs)} 个片段（{args.jobs} 并行）…")
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for n, name in enumerate(ex.map(work, jobs), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"  [{n}/{len(jobs)}] {name}")

    # ---- 训练/留验切分 ----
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
    print(f"完成：训练 {len(train)} / 留验 {len(held)}")
    print("训练答案分布:", dict(Counter(r["answer"] for r in train)))
    print("留验分项:", dict(Counter(r["kind"] for r in held)))


if __name__ == "__main__":
    main()
