#!/usr/bin/env python3
"""REALCOUNT v1 工厂（VOT-LT 版）：真实视频"离场-重现"计数评测集。

数据源：VOT2018-LT + VOT2019-LT（data.votchallenge.net，35+35 序列，单目标长期跟踪，
GT 框在目标离场期为 nan,nan,nan,nan —— 帧级验证过，nan=缺席）。

用法：
  python3 scripts/make_realcount_v1.py scan    # 扫描 → 候选窗 → 选 60 题 → manifest_eval.jsonl
  python3 scripts/make_realcount_v1.py export  # 按 manifest 用 ffmpeg 导出 clips/

episode 语义（进入事件计数）：absence 串 <MIN_GAP 帧视为闪断合并；可数进入 = 进入后可见
段 ≥MIN_VIS；窗口起点必须落在缺席段内（首个 episode 从"进入"开始），末尾 episode 允许
延伸到窗尾。窗长 5—20 s，fps 取 description（30）。
"""
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
RAW = CD / "data/votlt_raw"
OUT = CD / "data/realcount_v1"
FPS = 30.0
MIN_VIS, MIN_GAP = 30, 12        # 帧：可见段 ≥1.0s，缺席 ≥0.4s（与 count_v4 对齐）
WIN_MIN, WIN_MAX = 150, 750      # 5—25 s
TAIL = 44                        # 末尾 episode 后保留 1.5s
EVAL_PER_K = 20
MAX_PER_SEQ = 2                  # 每序列最多入选 2 窗（保多样性）
SEED = 42

# 序列名 → 中文类别（uncertain=True 进人工复核队列）
CLASS_MAP = {
    "ballet": ("跳舞的人", False), "bicycle": ("自行车", False), "bike1": ("自行车", False),
    "bike2": ("自行车", False), "bike3": ("自行车", False), "bird1": ("鸟", False),
    "bird2": ("鸟", False), "bird3": ("鸟", False), "car1": ("汽车", False),
    "car16": ("汽车", False), "car2": ("汽车", False), "car3": ("汽车", False),
    "car4": ("汽车", False), "car5": ("汽车", False), "car6": ("汽车", False),
    "car7": ("汽车", False), "car8": ("汽车", False), "car9": ("汽车", False),
    "carchase": ("汽车", False), "cat1": ("猫", True), "cat2": ("猫", False),
    "cat3": ("猫", False), "dog": ("狗", False), "dog1": ("狗", False),
    "dog2": ("狗", False), "dog3": ("狗", False), "dragon": ("龙形风筝", True),
    "fish1": ("鱼", False), "fish2": ("鱼", False), "fish3": ("鱼", False),
    "foliage": ("遮篷下的人", True), "following": ("骑车的人", True),
    "freestyle": ("游泳的人", True), "group1": ("人", True), "group2": ("人", True),
    "group3": ("人", True), "gym": ("健身的人", True), "hand": ("手", True),
    "hand2": ("手", True), "kangaroo": ("袋鼠", False), "kite": ("风筝", True),
    "laptop": ("笔记本电脑", True), "lion": ("狮子", False), "mailbox": ("邮箱", True),
    "monkey": ("猴子", False), "motorbike": ("摩托车", False), "people": ("人", True),
    "person": ("人", True), "rabbit": ("兔子", False), "race": ("赛艇", True),
    "robot": ("机器人", True), "sepia": ("马", True), "shark": ("鲨鱼", False),
    "sheep": ("羊", False), "ski": ("滑雪的人", True), "snooker": ("台球", True),
    "soccer1": ("足球运动员", True), "soccer2": ("足球运动员", True),
    "step": ("走下楼梯的人", True), "stroller": ("婴儿车", True),
    "surfboard": ("冲浪板", True), "tiger": ("老虎", False), "train": ("火车", False),
    "umbrella": ("撑伞的人", True), "wakeboard": ("滑水运动员", True),
    "zebra": ("斑马", False),
    # 2019-LT 新增
    "f1": ("赛车", True), "freesbiedog": ("狗", False), "helicopter": ("直升机", False),
    "liverRun": ("狗", True), "horse1": ("马", False), "horse2": ("马", False),
    "horse3": ("马", False), "fox": ("狐狸", True), "otter": ("水獭", True),
    "seagull": ("海鸥", True), "squirrel1": ("松鼠", False), "swan": ("天鹅", True),
    "turtle1": ("海龟", False), "wolf": ("狼", True), "bear1": ("熊", False),
    # 2018/2019-LT 其余（person* = 单人序列）
    "boat": ("船", False), "bull": ("公牛", False), "deer": ("鹿", False),
    "horseride": ("骑马的人", True), "kitesurfing": ("风筝冲浪的人", True),
    "longboard": ("滑板的人", True), "nissan": ("汽车", False), "parachute": ("降落伞", True),
    "person14": ("人", True), "person17": ("人", True), "person19": ("人", True),
    "person20": ("人", True), "person2": ("人", True), "person4": ("人", True),
    "person5": ("人", True), "person7": ("人", True), "rollerman": ("轮滑的人", True),
    "sitcom": ("sitcom 中的人", True), "skiing": ("滑雪的人", True),
    "sup": ("桨板的人", True), "tightrope": ("走钢丝的人", True),
    "uav1": ("无人机", False), "volkswagen": ("汽车", False),
    "warmup": ("热身的人", True), "wingsuit": ("翼装飞行者", True),
    "yamaha": ("摩托车", False),
}


def runs(flags, value):
    segs, s = [], None
    for i, v in enumerate(flags):
        if v == value and s is None:
            s = i
        elif v != value and s is not None:
            segs.append((s, i))
            s = None
    if s is not None:
        segs.append((s, len(flags)))
    return segs


def load_seq(seq_dir):
    gt_lines = (seq_dir / "groundtruth.txt").read_text().strip().split("\n")
    pres = []
    for l in gt_lines:
        vals = l.replace(",", " ").split()
        pres.append(0 if any(v.lower() == "nan" for v in vals[:4]) else 1)
    return pres, len(gt_lines)


def candidate_windows(pres, n):
    """两档窗口起点：strict=True 起点在首 episode 前的缺席段内（首个 episode 从
    "进入"开始，最优）；strict=False 起点=首可见段首帧附近（窗首即"已在场"，
    观看者计数仍良定义，次选）。末尾 episode 允许延伸到窗尾。"""
    flags = list(pres)
    for s, e in runs(flags, 0):                 # 短缺席串=闪断，合并
        if e - s < MIN_GAP:
            for i in range(s, e):
                flags[i] = 1
    abs_runs = runs(flags, 0)
    abs_start = {s: e for s, e in abs_runs}
    countable = []
    for s, e in runs(flags, 1):                 # 可见段 → 段首即"进入"
        if e - s >= MIN_VIS:
            countable.append(s)
    gaps = runs(flags, 0)

    def next_absence_start(t):
        for s, e in gaps:
            if s >= t:
                return s
        return n

    out = {}
    for k in (1, 2, 3):
        for i in range(len(countable) - k + 1):
            ts = countable[i:i + k]
            if ts[-1] - ts[0] > WIN_MAX:
                continue
            f1 = min(n - 1, ts[-1] + TAIL)
            for strict in (True, False):
                if strict:
                    pre = [s for s, e in gaps if e <= ts[0]]
                    if not pre:
                        continue
                    f0 = pre[-1]
                else:
                    f0 = max(0, ts[0] - 15)
                if not (WIN_MIN <= f1 - f0 + 1 <= WIN_MAX):
                    continue
                out.setdefault((k, strict), []).append({
                    "k": k, "f0": f0, "f1": f1 + 1, "strict_start": strict,
                    "episodes": [[t, min(next_absence_start(t), f1 + 1)] for t in ts]})
    res = {}
    for (k, strict), v in out.items():
        res.setdefault(k, []).extend(v[-3:])
    return res


def scan():
    seqs = sorted(d for d in RAW.iterdir()
                  if d.is_dir() and (d / "groundtruth.txt").exists())
    print(f"扫描 {len(seqs)} 序列 ...")
    rows, pool = [], []
    for d in seqs:
        name = d.name
        if name not in CLASS_MAP:
            print(f"  [未映射类别，跳过] {name}")
            continue
        pres, n = load_seq(d)
        cls, uncertain = CLASS_MAP[name]
        for k, wins in candidate_windows(pres, n).items():
            for w in wins:
                rows.append({"class": cls, "seq": name, "uncertain": uncertain,
                             "n_frames": n, "fps": FPS, **w})
        pool.append({"seq": name, "class": cls, "n_frames": n,
                     "absent_frames": n - sum(pres),
                     "k_full": len(runs(pres, 1))})
    print("候选窗按 k：", Counter(r["k"] for r in rows))
    print("有候选窗的序列：", len({r["seq"] for r in rows}))

    random.seed(SEED)
    eval_rows, per_seq = [], Counter()
    for k in (1, 2, 3):
        tiers = [
            lambda r: r["k"] == k and r["strict_start"] and not r["uncertain"],
            lambda r: r["k"] == k and r["strict_start"] and r["uncertain"],
            lambda r: r["k"] == k and not r["strict_start"] and not r["uncertain"],
            lambda r: r["k"] == k and not r["strict_start"] and r["uncertain"],
        ]
        cand = []
        for tier in tiers:
            c = [r for r in rows if tier(r) and per_seq[r["seq"]] < MAX_PER_SEQ]
            random.shuffle(c)
            cand.extend(c)
        for r in cand:
            if sum(1 for x in eval_rows if x["k"] == k) >= EVAL_PER_K:
                break
            if per_seq[r["seq"]] >= MAX_PER_SEQ:
                continue
            eval_rows.append(r)
            per_seq[r["seq"]] += 1
        if sum(1 for x in eval_rows if x["k"] == k) < EVAL_PER_K:
            cap = 3 if k == 3 else MAX_PER_SEQ          # k=3 稀缺，兜底放宽到 3 窗/序列
            c = [r for r in rows if r["k"] == k and r not in eval_rows
                 and per_seq[r["seq"]] < cap]
            random.shuffle(c)
            for r in c:
                if sum(1 for x in eval_rows if x["k"] == k) >= EVAL_PER_K:
                    break
                eval_rows.append(r)
                per_seq[r["seq"]] += 1
    print("入选：", Counter(r["k"] for r in eval_rows), "| 类分布：",
          Counter(r["class"] for r in eval_rows),
          "| 含 uncertain：", sum(1 for r in eval_rows if r["uncertain"]))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "episodes.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pool) + "\n")
    with (OUT / "manifest_eval.jsonl").open("w") as f:
        for j, r in enumerate(sorted(eval_rows, key=lambda r: (r["k"], r["seq"]))):
            name = f"rc_{r['seq']}_k{r['k']}_{j:03d}"
            arr = [1, 2, 3]
            random.shuffle(arr)
            letter = "ABC"[arr.index(r["k"])]
            prompt = (
                f"视频中{r['class']}总共独立地出现在画面中几次（离开画面后再次出现算新的一次）？\n"
                f"Options:\n(A) {arr[0]} 次\n(B) {arr[1]} 次\n(C) {arr[2]} 次\n"
                "Answer with the option's letter (A, B, or C) only. 只输出选项字母。")
            f.write(json.dumps({
                "file": f"realcount_v1/clips/{name}.mp4", "task": "general",
                "kind": "count_real", "k": r["k"], "class": r["class"],
                "seq": r["seq"], "fps": FPS, "window": [r["f0"], r["f1"]],
                "episodes": r["episodes"], "uncertain": r["uncertain"],
                "strict_start": r["strict_start"],
                "prompt": prompt, "answer": letter,
            }, ensure_ascii=False) + "\n")
    print(f"manifest（{len(eval_rows)} 题）→ {OUT / 'manifest_eval.jsonl'}")


def export():
    manifest = [json.loads(l) for l in (OUT / "manifest_eval.jsonl").open()]
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for r in manifest:
        out = CD / "data" / r["file"]
        if out.exists():
            continue
        f0, f1 = r["window"]
        subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-framerate", str(int(r["fps"])),
                        "-start_number", str(f0 + 1),
                        "-i", str(RAW / r["seq"] / "%08d.jpg"),
                        "-frames:v", str(f1 - f0),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", str(out)], check=True)
        print(f"  {out.name}  {f1 - f0} 帧 ({(f1 - f0) / FPS:.1f}s)")
    print(f"导出完成 → {clips}")


if __name__ == "__main__":
    {"scan": scan, "export": export}[sys.argv[1]]()
