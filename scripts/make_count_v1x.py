#!/usr/bin/env python3
"""v1 count 扩样（P1 缺口#1，2026-10-14）：80% 迁移数字从 n=15 扩到 n=90。

复刻 make_motion_qa.py count 配方逐参数（SZ=60、随机四色、恒 lr、ts=0.5、
win=min(bg-1,6)、mod 周期回绕、同 prompt 措辞），差异仅：新种子、k 严格平衡
（30×{1,2,3}）、新片名 mqx_*、GT 回绕法独立复核（质心跳变数+1==k 且在场率≥0.5）。
"""
import argparse
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_motion_qa import render, SZ, SUFFIX, COLORS  # noqa: E402
from make_count_v3 import probe_dur  # noqa: E402

OUT = ROOT / "data/count_v1x"
BRICKS = ROOT / "data/chain_m2/bricks"


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-200:])
    return r


def validate(clip: Path, k: int) -> bool:
    """v4 方法：红/任意纯色球质心 x 回绕数+1==k 且在场率≥0.5（lr 恒定）。"""
    import av
    import numpy as np
    import cv2
    c = av.open(str(clip))
    xs, pres = [], []
    for fr in c.decode(video=0):
        img = fr.to_ndarray(format="bgr24")
        m = ((img[:, :, 2] >= 215) & (img[:, :, 1] <= 40) & (img[:, :, 0] <= 40)
             ).astype(np.uint8)   # 红色复核（四色中红最稳；蓝绿黄样本抽检另行）
        n_lab, _, stats, _ = cv2.connectedComponentsWithStats(m)
        area = max([stats[l][4] for l in range(1, n_lab)] or [0])
        pres.append(area >= 400)
        ys, xz = np.nonzero(m)
        xs.append(float(xz.mean()) if len(xz) else np.nan)
    c.close()
    x = np.array(xs)
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return False
    jumps = sum(1 for a, b in zip(x[:-1], x[1:]) if abs(b - a) > 200)
    return (jumps + 1) == k and float(np.mean(pres)) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261014)
    ap.add_argument("--skip-validate", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    bgs = sorted(BRICKS.glob("*.mp4"))
    durs = {b: probe_dur(b) for b in bgs}
    short = [b for b in bgs if 4.0 <= durs[b] <= 7.0]
    rng.shuffle(short)
    si = 0

    rows, bad = [], 0
    for k in (1, 2, 3):
        i = 0
        while i < args.per_k:
            c_en, c_zh = COLORS[rng.randrange(4)]
            bg = short[si % len(short)]; si += 1
            win = min(durs[bg] - 1.0, 6.0)
            dst = clips / f"mqx_k{k}_{i:03d}.mp4"
            if not dst.exists():
                render(bg, dst, [{"color": c_en, "dr": "lr", "ts": 0.5,
                                  "te": 0.5 + win, "dur": win, "count": k}])
            if not args.skip_validate and c_en == "red" and not validate(dst, k):
                dst.unlink()
                bad += 1
                continue
            opts = [k] + rng.sample([x for x in (1, 2, 3) if x != k], 2)
            rng.shuffle(opts)
            ans = "ABC"[opts.index(k)]
            body = "\n".join(f"({'ABC'[j]}) {o} 次" for j, o in enumerate(opts))
            p = f"画面中{c_zh}方块总共完整地穿过画面几次？\nOptions:\n{body}{SUFFIX}"
            rows.append({"file": f"count_v1x/clips/{dst.name}", "task": "general",
                         "kind": "count", "prompt": p, "answer": ans, "k": k})
            i += 1
    rng.shuffle(rows)
    man = OUT / "manifest_eval.jsonl"
    man.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    from collections import Counter
    print(f"完成 {len(rows)} 条（k 分布 {dict(Counter(r['k'] for r in rows))}）→ {man}")
    if bad:
        print(f"红色样本 GT 复核弃样 {bad} 条")


if __name__ == "__main__":
    main()
