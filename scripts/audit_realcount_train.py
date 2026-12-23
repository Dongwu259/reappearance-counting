#!/usr/bin/env python3
"""Audit the 145 REALCOUNT training windows.

Two layers, mirroring the evaluation-set audit:
  1. automated GT consistency for every window (k, episode boundaries, start in
     absence, class mapping, clip length, edge-vs-occlusion heuristic);
  2. contact sheets (1 fps, GT box drawn) for every `uncertain` window, every
     automated warning, and a random sample of confident windows.

This is an AI-assisted audit, not a substitute for the author's blind review.
Outputs:
  data/realcount_v1/audit_train/auto_audit.json
  data/realcount_v1/audit_train/auto_audit.md
  data/realcount_v1/audit_train/sheets/*.png
  data/realcount_v1/audit_train/verdicts_template.json

Usage:
  python3 scripts/audit_realcount_train.py [--all-sheets] [--seed 7]
"""
import argparse
import json
import math
import random
import subprocess
from collections import Counter
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CD = Path(__file__).resolve().parents[1]
RAW = CD / "data/votlt_raw"
OUT = CD / "data/realcount_v1/audit_train"
MAN = CD / "data/realcount_v1/manifest_train_expanded_fixed.jsonl"
MIN_VIS, MIN_GAP = 30, 12
FONT = "/System/Library/Fonts/PingFang.ttc"


def class_map():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mrv1", CD / "scripts/make_realcount_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CLASS_MAP


def load_boxes(seq):
    p = RAW / seq / "groundtruth.txt"
    boxes = []
    for line in p.read_text().strip().splitlines():
        vals = line.replace(",", " ").split()
        try:
            x, y, w, h = map(float, vals[:4])
            boxes.append(None if any(math.isnan(v) for v in (x, y, w, h)) else (x, y, w, h))
        except Exception:
            boxes.append(None)
    return boxes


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


def expected_entries(pres):
    flags = list(pres)
    for s, e in runs(flags, 0):
        if e - s < MIN_GAP:
            for i in range(s, e):
                flags[i] = 1
    return [(s, e) for s, e in runs(flags, 1) if e - s >= MIN_VIS]


def edge_dist(box, W, H):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    return min(cx, cy, W - cx, H - cy) / min(W, H)


def audit_row(row, boxes, cmap):
    w0, w1 = row["window"]
    fps = float(row.get("fps", 30.0))
    pres = [boxes[i] is not None if i < len(boxes) else False for i in range(w0, w1)]
    entries = expected_entries(pres)
    flags = {}
    flags["k_ok"] = len(entries) == row["k"]
    strict = row.get("strict_start")
    if strict is None:
        flags["start_ok"] = None
    elif strict:
        flags["start_ok"] = not pres[0] if pres else False
    else:
        flags["start_ok"] = pres[0] if pres else False
    flags["class_ok"] = cmap.get(row["seq"], (None,))[0] == row["class"]
    clip = CD / "data" / row["file"]
    flags["clip_exists"] = clip.exists()
    nf = 0
    if flags["clip_exists"]:
        c = av.open(str(clip))
        nf = sum(1 for _ in c.decode(video=0))
        c.close()
    flags["clip_len_ok"] = abs(nf - (w1 - w0)) <= 2
    # episode boundaries map to visible runs
    def near_present(idx, radius=2):
        lo, hi = max(0, idx - radius), min(len(pres) - 1, idx + radius)
        return any(pres[lo:hi + 1])

    ep_ok, edge_flags = True, []
    for (a, b) in row["episodes"]:
        ia = min(len(pres) - 1, max(0, round(a * fps)))
        ib = min(len(pres) - 1, max(0, round(b * fps) - 1))
        if not near_present(ia) or not near_present(ib):
            ep_ok = False
        if pres[ia] and ia < len(pres):
            box = boxes[w0 + ia]
            if box is not None:
                W, H = 640, 480
                edge_flags.append(edge_dist(box, W, H))
    exp = [(round(s / fps, 3), round(min(e, w1 - w0) / fps, 3)) for s, e in entries]
    eps = row["episodes"]
    exact = (len(exp) == len(eps) and all(abs(a - c) < 0.05 and abs(b - d) < 0.05
                                          for (a, b), (c, d) in zip(exp, eps)))
    flags["episodes_ok"] = exact and len(eps) == row["k"]
    flags["edge_ok"] = all(d < 0.25 for d in edge_flags) if edge_flags else False
    flags["uncertain"] = bool(row.get("uncertain", False))
    hard = [k for k in ("k_ok", "start_ok", "class_ok", "clip_exists", "clip_len_ok", "episodes_ok") if flags[k] is False]
    flags["hard_fail"] = hard
    flags["soft_warn"] = [] if flags["edge_ok"] else ["episode boundary not near frame edge (possible occlusion)"]
    if flags["start_ok"] is None:
        flags["soft_warn"].append("strict_start missing; start semantics not checked")
    return flags, pres, entries


def sheet(row, boxes, out_path, max_frames=24):
    clip = CD / "data" / row["file"]
    c = av.open(str(clip))
    frames = []
    for i, f in enumerate(c.decode(video=0)):
        if i % 30 == 0 and len(frames) < max_frames:
            frames.append((i, f.to_ndarray(format="rgb24")))
    c.close()
    if not frames:
        return False
    cell_w, cell_h = 210, 158
    cols = 6
    rows = math.ceil(len(frames) / cols)
    header = 58
    canvas = Image.new("RGB", (cols * cell_w, header + rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        f14 = ImageFont.truetype(FONT, 14)
        f12 = ImageFont.truetype(FONT, 12)
        f11 = ImageFont.truetype(FONT, 11)
    except Exception:
        f14 = f12 = f11 = ImageFont.load_default()
    ep = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in row["episodes"])
    draw.text((6, 4), f"{Path(row['file']).name}  k={row['k']}  {row['class']}", fill="black", font=f14)
    draw.text((6, 24), f"episodes(s): {ep}   uncertain={row.get('uncertain', False)}", fill="black", font=f12)
    draw.text((6, 42), f"seq={row['seq']} window={row['window']} dur={row['dur_s']}s", fill="#444444", font=f11)
    W, H = 640, 480
    for idx, (fi, arr) in enumerate(frames):
        img = Image.fromarray(arr).convert("RGB")
        sx = cell_w / img.width
        sy = cell_h / img.height
        img = img.resize((cell_w, cell_h))
        box = boxes[row["window"][0] + fi] if row["window"][0] + fi < len(boxes) else None
        d = ImageDraw.Draw(img)
        if box is not None:
            x, y, w, h = box
            d.rectangle([x * sx, y * sy, (x + w) * sx, (y + h) * sy], outline="red", width=2)
        d.text((3, 3), f"{fi/30:.1f}s", fill="yellow", font=f11)
        r, cidx = divmod(idx, cols)
        canvas.paste(img, (cidx * cell_w, header + r * cell_h))
    canvas.save(out_path)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-sheets", action="store_true", help="render all 145 windows")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    cmap = class_map()
    rows = [json.loads(l) for l in MAN.read_text().splitlines() if l.strip()]
    boxes_cache = {}
    audit = []
    for r in rows:
        if r["seq"] not in boxes_cache:
            boxes_cache[r["seq"]] = load_boxes(r["seq"])
        flags, pres, entries = audit_row(r, boxes_cache[r["seq"]], cmap)
        audit.append({"file": r["file"], "k": r["k"], "seq": r["seq"],
                      "class": r["class"], "uncertain": bool(r.get("uncertain", False)),
                      "entries": len(entries), "flags": flags})

    (OUT / "auto_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    hard = [a for a in audit if a["flags"]["hard_fail"]]
    soft = [a for a in audit if a["flags"]["soft_warn"]]
    by_k = Counter(a["k"] for a in audit)
    lines = ["# REALCOUNT training-window audit (automated layer)", "",
             f"Windows: {len(audit)}; k = {dict(sorted(by_k.items()))}; uncertain flags: "
             f"{sum(a['uncertain'] for a in audit)}.", "",
             f"Hard failures: {len(hard)}; soft warnings: {len(soft)}.", ""]
    if hard:
        lines += ["| file | k | entries | failed checks |", "|---|---|---|---|"]
        for a in hard:
            lines.append(f"| {a['file']} | {a['k']} | {a['entries']} | {', '.join(a['flags']['hard_fail'])} |")
    lines += ["", "Automated checks: k, start in absence, class mapping, clip length, "
              "episode presence; soft check: episode boundaries near frame edge (possible occlusion)."]
    (OUT / "auto_audit.md").write_text("\n".join(lines) + "\n")

    # visual sample: all uncertain + all hard failures + 10 random confident
    rng = random.Random(args.seed)
    confident = [r for r in rows if not r.get("uncertain", False)]
    hard_files = {a["file"] for a in hard}
    selected = {r["file"]: r for r in rows if r.get("uncertain", False) or r["file"] in hard_files}
    for r in rng.sample(confident, min(10, len(confident))):
        selected.setdefault(r["file"], r)
    if args.all_sheets:
        selected = {r["file"]: r for r in rows}
    made = 0
    for r in selected.values():
        if r["seq"] not in boxes_cache:
            boxes_cache[r["seq"]] = load_boxes(r["seq"])
        name = Path(r["file"]).stem + ".png"
        if sheet(r, boxes_cache[r["seq"]], OUT / "sheets" / name):
            made += 1
    template = {a["file"]: {"k_ok": None, "episodes_ok": None, "class_ok": None,
                            "multi_instance": None, "first_person": None,
                            "occlusion_ambiguity": None, "notes": ""} for a in audit}
    (OUT / "verdicts_template.json").write_text(json.dumps(template, ensure_ascii=False, indent=1))
    print(f"audit: {len(audit)} windows; hard {len(hard)}; soft {len(soft)}; sheets {made}")
    print("->", OUT)


if __name__ == "__main__":
    main()
