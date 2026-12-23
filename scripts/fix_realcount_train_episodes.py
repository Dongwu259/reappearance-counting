#!/usr/bin/env python3
"""Repair REALCOUNT training-window episodes from the VOT GT presence signal.

The old `make_realcount_v1.py` candidate builder set every episode end to the
next absence run *starting at the entry frame* (usually missing) and therefore
fell back to the sequence/window end. In `manifest_train_expanded.jsonl`, 75 of
145 windows (all `clips_train/` rows) have overlapping episodes ending at the
clip end. The `clips_train2/` rows were built by the fixed `make_realcount_train2.py`
and are correct.

This script recomputes episodes for every window from GT:
  - merge absences shorter than 12 frames (0.4 s);
  - keep visible runs >= 30 frames (1.0 s);
  - episode = [run start, next absence start], clipped to the window.

Outputs:
  data/realcount_v1/manifest_train_expanded_fixed.jsonl
  data/realcount_v1/episode_repair_report.json

Usage: python3 scripts/fix_realcount_train_episodes.py
"""
import json
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
RAW = CD / "data/votlt_raw"
SRC = CD / "data/realcount_v1/manifest_train_expanded.jsonl"
DST = CD / "data/realcount_v1/manifest_train_expanded_fixed.jsonl"
REPORT = CD / "data/realcount_v1/episode_repair_report.json"
FPS, MIN_VIS, MIN_GAP = 30.0, 30, 12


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


def load_presence(seq):
    p = RAW / seq / "groundtruth.txt"
    out = []
    for line in p.read_text().strip().splitlines():
        vals = line.replace(",", " ").split()
        out.append(0 if any(v.lower() == "nan" for v in vals[:4]) else 1)
    return out


def episodes_for(row, presence):
    w0, w1 = row["window"]
    flags = list(presence[w0:w1])
    for s, e in runs(flags, 0):
        if e - s < MIN_GAP:
            for i in range(s, e):
                flags[i] = 1
    vis = [(s, e) for s, e in runs(flags, 1) if e - s >= MIN_VIS]
    eps = []
    for s, e in vis:
        # end is the visible-run end, clipped to the window
        eps.append([round(s / FPS, 3), round(min(e, w1 - w0) / FPS, 3)])
    return eps, len(vis)


def main():
    rows = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
    cache, fixed, changed, bad_k = {}, [], [], []
    before_overlap = before_end = after_overlap = after_end = 0
    for r in rows:
        if r["seq"] not in cache:
            cache[r["seq"]] = load_presence(r["seq"])
        eps, nvis = episodes_for(r, cache[r["seq"]])
        eps_before = r["episodes"]
        ov_b = any(eps_before[i][1] > eps_before[i + 1][0] + 1e-6
                   for i in range(len(eps_before) - 1))
        end_b = any(abs(b - r["dur_s"]) < 0.05 for a, b in eps_before)
        before_overlap += ov_b
        before_end += end_b
        ov_a = any(eps[i][1] > eps[i + 1][0] + 1e-6 for i in range(len(eps) - 1))
        end_a = any(abs(b - r["dur_s"]) < 0.05 for a, b in eps)
        after_overlap += ov_a
        after_end += end_a
        if len(eps) != r["k"]:
            bad_k.append({"file": r["file"], "k": r["k"], "recomputed": len(eps), "episodes": eps})
        new = dict(r)
        new["episodes"] = eps
        fixed.append(new)
        if eps != eps_before:
            changed.append({"file": r["file"], "k": r["k"],
                            "before": eps_before, "after": eps})
    DST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fixed) + "\n")
    report = {
        "rows": len(rows),
        "changed": len(changed),
        "before": {"overlap_rows": before_overlap, "end_at_clip_rows": before_end},
        "after": {"overlap_rows": after_overlap, "end_at_clip_rows": after_end},
        "k_mismatch": bad_k,
        "changed_rows": changed,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"rows={len(rows)} changed={len(changed)}")
    print(f"overlap rows {before_overlap} -> {after_overlap}; "
          f"end-at-clip rows {before_end} -> {after_end}")
    print(f"k mismatches: {len(bad_k)}")
    for x in bad_k[:10]:
        print("  ", x["file"], "k", x["k"], "recomputed", x["recomputed"])
    print("->", DST)
    print("->", REPORT)


if __name__ == "__main__":
    main()
