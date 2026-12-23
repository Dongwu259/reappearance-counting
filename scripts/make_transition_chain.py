#!/usr/bin/env python3
"""链式转场数据工厂：真实素材片段 + ffmpeg xfade → "视频+转场+视频+…" 长链训练数据。

替代人工 Final Cut Pro 工程：真值（类型/时间点/时长）由构造即知，无需标注。

素材池（三层）：
  1. TempCompass 本地真实视频（data/tempcompass/videos）→ 切 4-8s 归一化"砖块"
  2. FCP 模板导出的干净片段（data/real_transitions，避开模板自带 3 个转场）
  3. lavfi 动态背景（mandelbrot/life/cellauto/testsrc2…，多样性补充）

输出（--out 默认 data/chain_m2）：
  bricks/*.mp4 + bricks.json     归一化素材砖块（448x448@24fps, 无声）
  chains/chain_XXX.mp4 + .json   长链视频 + parsed 式真值（兼容 split_real_transitions）
  samples/clips + manifest.jsonl 逐转场评测/训练样本（随机上下文，seed 43）
                                    manifest 路径相对 data/，兼容 prep_m1 / eval_transitions_m1

转场词表：核心 9 类沿用 M1（hardcut/fade/wipeleft/circleopen/slideleft/fadewhite/
fadeblack/zoomin/dissolve，xfade 同名直映）+ 扩展类型标 "xfade:<name>"（检测/时间
定位指标立即可用，类型精确率待 M2 扩词表训练）。hardcut 用 concat 真硬切。

用法：
  .venv/bin/python3 scripts/make_transition_chain.py --test   # 1 条链冒烟
  .venv/bin/python3 scripts/make_transition_chain.py          # 正式批量
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 核心词表：与 eval_transitions.TYPES 一致（xfade 同名直映）
CORE_SOFT = ["fade", "wipeleft", "circleopen", "slideleft",
             "fadewhite", "fadeblack", "zoomin", "dissolve"]
# 扩展词表：ffmpeg 8 xfade 全集 − 核心（检测/时间定位可用，类型待扩训）
EXTENDED = [
    "wiperight", "wipeup", "wipedown", "slideright", "slideup", "slidedown",
    "circlecrop", "rectcrop", "distance", "radial",
    "smoothleft", "smoothright", "smoothup", "smoothdown",
    "circleclose", "vertopen", "vertclose", "horzopen", "horzclose",
    "pixelize", "diagtl", "diagtr", "diagbl", "diagbr",
    "hlslice", "hrslice", "vuslice", "vdslice", "hblur", "fadegrays",
    "wipetl", "wipetr", "wipebl", "wipebr", "squeezeh", "squeezev",
    "fadefast", "fadeslow", "hlwind", "hrwind", "vuwind", "vdwind",
    "coverleft", "coverright", "coverup", "coverdown",
    "revealleft", "revealright", "revealup", "revealdown",
]
# lavfi 砖块：动态、互不相同的生成器（只作多样性补充，占比 ~15%）
LAVFI_SOURCES = [
    ("mandelbrot_z1", "mandelbrot=s=448x448:start_scale=3:end_scale=0.3:end_pts=6"),
    ("mandelbrot_z2", "mandelbrot=s=448x448:start_scale=0.3:end_scale=0.05:end_pts=6"),
    ("mandelbrot_z3", "mandelbrot=s=448x448:start_scale=0.5:end_scale=1.5:end_pts=6:morphamp=0.05"),
    ("life_r1", "life=s=448x448:mold=10:ratio=0.12:death_color=#40A0E0:life_color=#FFFFFF"),
    ("life_r2", "life=s=448x448:mold=5:ratio=0.2:death_color=#E04040:life_color=#40E080"),
    ("cellauto_r1", "cellauto=s=448x448:rule=110"),
    ("cellauto_r2", "cellauto=s=448x448:rule=30"),
    ("cellauto_r3", "cellauto=s=448x448:rule=90"),
    ("testsrc2_hi", "testsrc2=s=448x448:r=24"),
    ("rgb_hue", "color=c=red:s=448x448,hue=H=2*PI*t"),
    ("rgb_hue2", "color=c=blue:s=448x448,hue=H=PI*t"),
    ("gradients_mv", "gradients=s=896x896:n=8,crop=448:448:x='mod(t*60,448)':y=0"),
    ("smpte_mv", "smptehdbars=s=896x448,crop=448:448:x='mod(t*80,448)':y=0"),
    ("noise_gray", "nullsrc=s=448x448,noise=alls=60:allf=t+u"),
]

NORM_VF = ("scale=448:448:force_original_aspect_ratio=decrease,"
           "pad=448:448:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1,format=yuv420p")


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"命令失败({r.returncode}): {' '.join(map(str, cmd[:6]))}…\n{r.stderr[-1500:]}")
    return r


def probe_dur(path: Path) -> float:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
              "-of", "csv=p=0", str(path)])
    return float(out.stdout.strip())


def cut_brick(src: Path, dst: Path, ss: float, t: float, lavfi: str = None) -> float:
    """渲染单个砖块，幂等（已存在则直接探测时长）。返回实际时长。"""
    if dst.exists():
        try:
            return probe_dur(dst)
        except Exception:
            dst.unlink()
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if lavfi:
        cmd += ["-f", "lavfi", "-i", lavfi, "-t", f"{t:.3f}"]
    else:
        cmd += ["-ss", f"{ss:.3f}", "-i", str(src), "-t", f"{t:.3f}"]
    cmd += ["-vf", NORM_VF if not lavfi else "format=yuv420p",
            "-r", "24", "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "21", str(dst)]
    sh(cmd)
    return probe_dur(dst)


def build_bricks(out: Path, rng: random.Random, log=print) -> list:
    """归一化素材砖块库。返回 [{file,dur,src}]。"""
    bdir = out / "bricks"
    bdir.mkdir(parents=True, exist_ok=True)
    meta_p = bdir / "bricks.json"
    if meta_p.exists():
        log("  砖块库已存在，跳过")
        return json.loads(meta_p.read_text())

    bricks = []
    # 1) TempCompass 真实素材：每条视频最多 3 块
    tc_dir = ROOT / "data/tempcompass/videos"
    tc_files = sorted(tc_dir.glob("*.mp4"))
    n_tc = 0
    for vf in tc_files:
        d = probe_dur(vf)
        if d < 5.0:
            continue
        for j in range(min(3, int(d // 5) + 1)):
            t = rng.uniform(4.0, min(8.0, d - 0.5))
            if d - t < 0.5:
                continue
            ss = rng.uniform(0, d - t)
            name = f"tc_{vf.stem[:18]}_{j}"
            dst = bdir / f"{name}.mp4"
            dur = cut_brick(vf, dst, ss, t)
            bricks.append({"file": str(dst.relative_to(out)), "dur": round(dur, 3),
                           "src": f"tempcompass/{vf.stem}"})
            n_tc += 1
    log(f"  TempCompass 砖块 {n_tc}")

    # 2) FCP 模板导出干净片段（避开 9.0-16.1 内的 3 个转场区间，留 0.3s 边距）
    tpl = ROOT / "data/real_transitions/template_export.mp4"
    info = json.loads((ROOT / "data/real_transitions/template_parsed.json").read_text())
    prev, spans = 0.0, []
    for tr in info["transitions"]:
        spans.append((prev, tr["start_s"] - 0.3)); prev = tr["end_s"] + 0.3
    spans.append((prev, info["sequence_duration_s"] - 0.3))
    spans = [(a, b) for a, b in spans if b - a > 4.5]
    n_tpl = 0
    for j in range(20):
        a, b = rng.choice(spans)
        t = rng.uniform(4.0, min(8.0, b - a))
        ss = rng.uniform(a, b - t)
        dst = bdir / f"tpl_{j:02d}.mp4"
        dur = cut_brick(tpl, dst, ss, t)
        bricks.append({"file": str(dst.relative_to(out)), "dur": round(dur, 3),
                       "src": "fcp_template"})
        n_tpl += 1
    log(f"  FCP 模板砖块 {n_tpl}")

    # 3) lavfi 动态背景
    for name, src_expr in LAVFI_SOURCES:
        t = rng.uniform(4.0, 8.0)
        dst = bdir / f"lavfi_{name}.mp4"
        dur = cut_brick(None, dst, 0, t, lavfi=src_expr + ",fps=24")
        bricks.append({"file": str(dst.relative_to(out)), "dur": round(dur, 3),
                       "src": f"lavfi/{name}"})
    log(f"  lavfi 砖块 {len(LAVFI_SOURCES)}")

    meta_p.write_text(json.dumps(bricks, ensure_ascii=False, indent=1))
    return bricks


def build_chain(bricks: list, rng: random.Random, seg_range=None) -> tuple:
    """选砖 + 抽接合部 → (chain_spec, gt_transitions)。
    chain_spec: [(brick, junction)]，junction=None 表示首段；
    junction: dict(kind, type, dur)  kind ∈ {xfade, concat}
    """
    lo, hi = seg_range or (8, 13)
    n_seg = rng.randint(lo, hi)
    pool = bricks * 2  # 允许有限复用（不同链之间）
    picked, used = [], set()
    while len(picked) < n_seg:
        b = rng.choice(pool)
        if b["file"] in used and len(used) < len(bricks):
            continue
        used.add(b["file"])
        picked.append(b)

    chain, gt = [], []
    for i, b in enumerate(picked):
        if i == 0:
            chain.append((b, None))
            continue
        soft = rng.random() < 0.72
        if soft:
            if rng.random() < 0.55:
                ttype = rng.choice(CORE_SOFT)
            else:
                ttype = rng.choice(EXTENDED)
            tdur = rng.choices([0.5, 0.75, 1.0, 1.5, 2.0],
                               weights=[0.30, 0.25, 0.25, 0.12, 0.08])[0]
            chain.append((b, {"kind": "xfade", "type": ttype, "dur": tdur}))
        else:
            chain.append((b, {"kind": "concat", "type": "hardcut", "dur": 0.0}))
    return chain


def render_chain(out: Path, idx: int, chain: list, log=print) -> dict:
    """渲染单链。返回 parsed 式真值 dict。"""
    cdir = out / "chains"
    dst = cdir / f"chain_{idx:03d}.mp4"
    inputs, filters = [], []
    # 输入归一化：砖块间 SAR 元数据有微小差异（pad 来源不同），concat 严格校验
    for i in range(len(chain)):
        filters.append(f"[{i}:v]setsar=1,fps=24[n{i}]")
    cur = "[n0]"
    total = chain[0][0]["dur"]
    gt = []
    for i, (b, j) in enumerate(chain):
        inputs += ["-i", str(out / b["file"])]
        if j is None:
            continue
        nxt = f"[v{i:02d}]"
        if j["kind"] == "xfade":
            off = total - j["dur"]
            filters.append(
                f"{cur}[n{i}]xfade=transition={j['type']}:"
                f"duration={j['dur']:.3f}:offset={off:.3f}{nxt}")
            gt.append({"fcp_name": j["type"], "type": j["type"],
                       "start_s": round(off, 3), "end_s": round(total, 3),
                       "duration_s": j["dur"]})
            total = total + b["dur"] - j["dur"]
        else:  # 真硬切：concat（输出 tb 归一回 1/24，否则后续 xfade 校验失败）
            filters.append(f"{cur}[n{i}]concat=n=2:v=1:a=0,settb=1/24{nxt}")
            gt.append({"fcp_name": "hardcut", "type": "hardcut",
                       "start_s": round(total, 3), "end_s": round(total, 3),
                       "duration_s": 0.0})
            total += b["dur"]
        cur = nxt
    audio_idx = len(chain)  # anullsrc 放最后
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
           "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
           "-filter_complex", ";".join(filters + [f"{cur}format=yuv420p[vout]"]),
           "-map", "[vout]", "-map", f"{audio_idx}:a", "-shortest",
           "-c:v", "libx264", "-preset", "fast", "-crf", "20",
           "-c:a", "aac", "-ar", "16000", str(dst)]
    sh(cmd)
    real_dur = probe_dur(dst)
    if abs(real_dur - total) > 0.2:
        log(f"  ⚠ chain_{idx:03d} 时长偏差 {real_dur:.2f} vs 预期 {total:.2f}")

    info = {"project": f"chain_{idx:03d}",
            "sequence_duration_s": round(real_dur, 3),
            "n_clips": len(chain), "n_transitions": len(gt),
            "transitions": gt,
            "clips": [{"file": b["file"], "duration": b["dur"], "src": b["src"]}
                      for b, _ in chain]}
    (cdir / f"chain_{idx:03d}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1))
    return info


def cut_samples(out: Path, infos: list, rng: random.Random, log=print) -> list:
    """逐转场切样本（随机上下文 1.5-3.5s，seed 固定）。返回 manifest 行。"""
    sdir = out / "samples" / "clips"
    sdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for info in infos:
        vdur = info["sequence_duration_s"]
        for t in info["transitions"]:
            s, e = t["start_s"], t["end_s"]
            cb, ca = rng.uniform(1.5, 3.5), rng.uniform(1.5, 3.5)
            cs, ce = max(0.0, s - cb), min(vdur, e + ca)
            if ce - cs < 1.5:
                continue
            label = t["fcp_name"]
            name = f"xf_{len(rows):04d}_{label}"
            dst = sdir / f"{name}.mp4"
            sh(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{cs:.3f}", "-i", str(out / "chains" / f"{info['project']}.mp4"),
                "-t", f"{ce - cs:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-c:a", "aac", "-ar", "16000", str(dst)])
            rows.append({
                "file": str(dst.relative_to(ROOT / "data")),
                "duration_s": round(ce - cs, 3),
                "fcp_name": label,
                "transition": {
                    "type": t["type"] if t["type"] in CORE_SOFT + ["hardcut"]
                           else f"xfade:{t['type']}",
                    "start_s": round(s - cs, 3),
                    "end_s": round(e - cs, 3),
                    "duration_s": t["duration_s"],
                },
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/chain_m2")
    ap.add_argument("--n-chains", type=int, default=50)
    ap.add_argument("--seg-range", default="8-13",
                    help="每链段数范围 lo-hi（长链模式如 50-60 ≈ 5 分钟）")
    ap.add_argument("--start-idx", type=int, default=0,
                    help="链编号起点（追加长链时避开已有编号）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test", action="store_true", help="1 条链冒烟 + 抽帧检查")
    args = ap.parse_args()

    lo, hi = map(int, args.seg_range.split("-"))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print("[1/3] 构建素材砖块库…")
    bricks = build_bricks(out, rng)
    print(f"      共 {len(bricks)} 块")

    print("[2/3] 渲染转场长链…")
    (out / "chains").mkdir(exist_ok=True)
    n = 1 if args.test else args.n_chains
    infos = []
    for i in range(n):
        infos.append(render_chain(out, args.start_idx + i,
                                  build_chain(bricks, rng, seg_range=(lo, hi))))
        print(f"      chain_{i:03d}: {infos[-1]['sequence_duration_s']}s, "
              f"{infos[-1]['n_transitions']} 个接合部")

    if args.test:
        info = infos[0]
        fdir = out / "test_frames"
        fdir.mkdir(exist_ok=True)
        for t in info["transitions"][:3]:
            mid = (t["start_s"] + t["end_s"]) / 2
            sh(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{mid:.3f}", "-i", str(out / "chains/chain_000.mp4"),
                "-frames:v", "1", str(fdir / f"mid_{t['fcp_name']}.png")])
        print(f"真值: {json.dumps(info['transitions'], ensure_ascii=False)}")
        print(f"冒烟帧 → {fdir}")
        return

    if lo > 20:  # 长链：流式评测自行切块，无需逐转场样本
        from collections import Counter
        hist = Counter(t["type"] for info in infos for t in info["transitions"])
        n_hard = hist.pop("hardcut", 0)
        print(f"\n长链完成：{n} 链 / {sum(i['n_transitions'] for i in infos)} 接合部"
              f"（转场 {sum(i['n_transitions'] for i in infos)-n_hard}，硬切 {n_hard}）")
        print(f"类型分布: {dict(hist.most_common(10))} …")
        return

    print("[3/3] 逐转场切样本…")
    cut_rng = random.Random(43)
    rows = cut_samples(out, infos, cut_rng)
    # manifest 放 out 顶层：eval/prep 以 manifest.parent.parent 为 data/ 基准解析 file
    with (out / "manifest.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    hist = Counter(r["transition"]["type"] for r in rows)
    n_hard = hist.pop("hardcut", 0)
    print(f"\n完成：{n} 链 / {len(rows)} 样本（转场 {len(rows)-n_hard}，硬切 {n_hard}）")
    print(f"类型分布: {dict(hist.most_common())}")


if __name__ == "__main__":
    main()
