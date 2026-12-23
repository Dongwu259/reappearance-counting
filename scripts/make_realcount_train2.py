#!/usr/bin/env python3
"""REALCOUNT 训练窗扩展（研究 a，2026-10-18）。

动机：§9 的 75 个可用训练窗 k 失衡（1:11 / 2:33 / 3:31），适配器学成“答 3”的
先验。本脚本从 VOT-LT 非评测区间再生成一批训练窗，目标：
  - k 平衡（每 k 约 45 窗，1:1:1）；
  - 每序列每 k ≤3 窗，避开既有 131 训练窗（窗起点 ±1s 视为重复）；
  - 严格排除 manifest_eval_full60 的帧区间（评测/审计窗完全不进训练）；
  - 窗长 4–20s（便于落在 MPS 反向的 8k token 预算内）。

导出带静音 AAC 轨（训练用 use_audio_in_video=True 要求有音轨）。

用法：
  .venv/bin/python3 scripts/make_realcount_train2.py gen     # 生成清单 + 导出 clip
产物：data/realcount_v1/manifest_train2_raw.jsonl + clips_train2/
"""
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD / "scripts"))

from make_realcount_v1 import (CLASS_MAP, FPS, MIN_GAP, MIN_VIS, RAW, TAIL,  # noqa: E402
                               OUT, load_seq, runs)

WIN_MIN, WIN_MAX = 120, 750       # 4–25 s（25s 上限恢复 k=1 长缺席候选；预算后过滤）
PER_SEQ_K = 3                     # 每序列每 k 上限
TARGET_PER_K = 45                 # 目标每 k 窗数
SEED = 7
EXIST = OUT / "manifest_train.jsonl"
FULL60 = OUT / "manifest_eval_full60.jsonl"
MANIFEST = OUT / "manifest_train2_raw.jsonl"


def episode_end(flags):
    """entry 起点 → 下一个缺席段起点（无则序列末）。"""
    ends = {}
    for s, e in runs(flags, 1):
        nxt = [a for a, _ in runs(flags, 0) if a >= e]
        # 可见段结束 e 是缺席段起点（若存在），这正是 episode 结束
        ends[s] = nxt[0] if nxt else len(flags)
    return ends


def build_pool():
    excluded = defaultdict(list)
    # 评测窗（含 refill 增量）与审计前 60 窗都不得进入训练
    for man in (FULL60, OUT / "manifest_eval.jsonl"):
        for row in map(json.loads, open(man)):
            excluded[row["seq"]].append(tuple(row["window"]))
    used = defaultdict(list)
    for row in map(json.loads, open(EXIST)):
        mid = (row["window"][0] + row["window"][1]) / 2
        used[row["seq"]].append(mid / FPS)

    pool = []
    for d in sorted(x for x in RAW.iterdir()
                    if x.is_dir() and (x / "groundtruth.txt").exists()):
        name = d.name
        if name not in CLASS_MAP:
            continue
        cls, uncertain = CLASS_MAP[name]
        pres, n = load_seq(d)
        flags = list(pres)
        for s, e in runs(flags, 0):
            if e - s < MIN_GAP:
                for i in range(s, e):
                    flags[i] = 1
        abs_runs = runs(flags, 0)
        entries = [s for s, e in runs(flags, 1) if e - s >= MIN_VIS]
        ends = episode_end(flags)
        for k in (1, 2, 3):
            for i in range(len(entries) - k + 1):
                t0 = entries[i]
                tlast = entries[i + k - 1]
                pre = [s for s, e in abs_runs if e <= t0]
                strict = bool(pre)
                f0 = pre[-1] if strict else max(0, t0 - 15)
                f1 = min(n - 1, tlast + TAIL)
                if not (WIN_MIN <= f1 - f0 + 1 <= WIN_MAX):
                    continue
                if any(not (f1 + 1 <= s0 or f0 >= s1) for s0, s1 in excluded[name]):
                    continue
                span_s = (f0 + f1) / 2 / FPS
                if any(abs(span_s - u) < 1.0 for u in used[name]):
                    continue
                eps = [[round((t - f0) / FPS, 2),
                        round((min(ends.get(t, n), f1 + 1) - f0) / FPS, 2)]
                       for t in entries[i:i + k]]
                pool.append({"class": cls, "seq": name, "uncertain": uncertain,
                             "n_frames": n, "fps": FPS, "k": k, "f0": f0, "f1": f1 + 1,
                             "strict_start": strict, "episodes": eps})
    return pool


def select(pool):
    random.seed(SEED)
    by = defaultdict(list)
    for r in pool:
        by[(r["k"], r["seq"])].append(r)
    chosen, per_seq_k = [], Counter()
    for k in (1, 2, 3):
        tiers = [
            lambda r: r["strict_start"] and not r["uncertain"],
            lambda r: r["strict_start"] and r["uncertain"],
            lambda r: not r["strict_start"] and not r["uncertain"],
            lambda r: not r["strict_start"] and r["uncertain"],
        ]
        cand = []
        for tier in tiers:
            for (kk, seq), rows in by.items():
                if kk != k:
                    continue
                c = [r for r in rows if tier(r)]
                random.shuffle(c)
                cand.extend(c)
        random.shuffle(cand)
        got = 0
        for r in cand:
            if got >= TARGET_PER_K:
                break
            key = (k, r["seq"])
            if per_seq_k[key] >= PER_SEQ_K:
                continue
            chosen.append(r)
            per_seq_k[key] += 1
            got += 1
    random.shuffle(chosen)
    return chosen


def export(rows):
    clips = OUT / "clips_train2"
    clips.mkdir(parents=True, exist_ok=True)
    for j, r in enumerate(rows):
        name = f"tr2_{r['seq']}_k{r['k']}_{j:04d}"
        out = clips / f"{name}.mp4"
        r["file"] = f"realcount_v1/clips_train2/{name}.mp4"
        r["dur_s"] = round((r["f1"] - r["f0"]) / FPS, 2)
        if out.exists():
            continue
        subprocess.run([
            "ffmpeg", "-y", "-v", "quiet",
            "-framerate", str(int(FPS)), "-start_number", str(r["f0"] + 1),
            "-i", str(RAW / r["seq"] / "%08d.jpg"),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=16000",
            "-frames:v", str(r["f1"] - r["f0"]),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
            "-c:a", "aac", "-shortest", str(out)], check=True)
        if (j + 1) % 30 == 0:
            print(f"  [{j+1}/{len(rows)}] 导出", flush=True)
    print(f"导出完成 {len(rows)} → {clips}")


def write_manifest(rows):
    arr = [1, 2, 3]
    prompt_cache = {}
    with MANIFEST.open("w") as f:
        for r in rows:
            a = list(arr)
            random.shuffle(a)
            letter = "ABC"[a.index(r["k"])]
            prompt = (f"视频中{r['class']}总共独立地出现在画面中几次"
                      f"（离开画面后再次出现算新的一次）？\nOptions:\n"
                      f"(A) {a[0]} 次\n(B) {a[1]} 次\n(C) {a[2]} 次\n"
                      "Answer with the option's letter (A, B, or C) only. 只输出选项字母。")
            f.write(json.dumps({
                "file": r["file"], "task": "general", "kind": "count_real",
                "k": r["k"], "class": r["class"], "seq": r["seq"], "fps": FPS,
                "window": [r["f0"], r["f1"]], "episodes": r["episodes"],
                "dur_s": r["dur_s"], "uncertain": r["uncertain"],
                "strict_start": r["strict_start"], "prompt": prompt, "answer": letter,
            }, ensure_ascii=False) + "\n")
    print(f"清单 {len(rows)} → {MANIFEST}")


def main():
    pool = build_pool()
    print("候选池:", len(pool), "| k 分布:", Counter(r["k"] for r in pool),
          "| 序列:", len({r["seq"] for r in pool}))
    rows = select(pool)
    print("入选:", len(rows), "| k:", Counter(r["k"] for r in rows),
          "| 序列:", len({r["seq"] for r in rows}),
          "| strict:", sum(r["strict_start"] for r in rows),
          "| uncertain:", sum(r["uncertain"] for r in rows))
    export(rows)
    write_manifest(rows)


if __name__ == "__main__":
    main()
