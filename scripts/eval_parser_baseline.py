#!/usr/bin/env python3
"""Deterministic parser baseline for the P1 event-symbol channel.

The P1 reader answers a three-way count question from a symbol timeline. This
script asks whether the LLM is needed at all: it takes the *same* timeline
(deployed head or GT) and counts maximal runs of '#' with a regex, then maps the
count to the option letter the manifest offers.

Reported per timeline source:
  * exact letter accuracy under the manifest's option permutation,
  * count accuracy before letter mapping,
  * raw (k=0 allowed) vs clamped (k clipped to the offered 1..3) counts,
  * the per-clip timeline and both counts, for audit.

Reference numbers (same 18 clips):
  reader @ head timelines (clean_head_e2_head) 61.1% (11/18)
  reader @ GT   timelines (clean_oracle_e3_gt) 100%   (18/18 strict)
  deterministic parser @ GT                     reported here (expected 18/18)
  deterministic parser @ shuffled (content-free) reported here (expected 3/18)

Usage
  python3 scripts/eval_parser_baseline.py \
      --manifest data/realcount_v1/manifest_eval.jsonl \
      --out results/eval_realcount/parser_baseline.json
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD / "scripts"))
sys.path.insert(0, str(CD))

from src.event_symbols import n_slots, probe_fps, timeline_gt, timeline_head  # noqa: E402
from src.fast_flow import FastFlowConnector  # noqa: E402

OPT = re.compile(r"\(([A-C])\)\s*(\d+)\s*次")


def letter_for_count(prompt, k):
    """Map an integer count to the letter this manifest row assigns to it."""
    for letter, n in OPT.findall(prompt):
        if int(n) == k:
            return letter
    return None


def parse_k(timeline):
    """One presence episode = one maximal run of '#'."""
    return len(re.findall(r"#+", timeline))


def duration_s(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout.strip()
    return float(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(CD / "data/realcount_v1/manifest_eval.jsonl"))
    ap.add_argument("--connector", default=str(CD / "results/arm2_run/ckpt_final.pt"))
    ap.add_argument("--videomae", default=str(CD / "models/videomae-base"))
    ap.add_argument("--head", default=str(CD / "results/presence_head_real_v2.pt"))
    ap.add_argument("--shuffled", default=str(CD / "results/eval_realcount/vot18_shuffled_timelines.json"))
    ap.add_argument("--slot-cap", type=int, default=50)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(CD / "results/eval_realcount/parser_baseline.json"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest)]
    if args.limit:
        rows = rows[:args.limit]
    base = Path(args.manifest).resolve().parent.parent

    ck = torch.load(args.connector, map_location="cpu", weights_only=True)
    ck_args = ck.get("args", {})
    conn = FastFlowConnector(args.videomae, hidden_size=3584,
                             pool_mode=ck_args.get("pool", "uniform"),
                             aux_head=ck_args.get("aux_head", False),
                             diff_channel=ck_args.get("diff_channel", False))
    conn.load_state_dict(ck["connector"])
    conn.to(args.device).eval()

    shuffled = json.loads(Path(args.shuffled).read_text()) if Path(args.shuffled).exists() else {}
    recs = []
    for i, r in enumerate(rows):
        video = base / r["file"]
        dur = duration_s(video)
        V = n_slots(dur, probe_fps(str(video)), cap=args.slot_cap)
        tl_head = timeline_head(conn, args.head, str(video), device=args.device,
                                slot_cap=args.slot_cap)
        tl_gt = timeline_gt(r["episodes"], V, dur)
        tl_sh = shuffled.get(r["file"], {}).get("shuffled")
        gold_k = int(r["k"])
        rec = {"file": r["file"], "gold_k": gold_k, "gold_letter": r["answer"],
               "dur_s": round(dur, 3), "V": V,
               "timeline_head": tl_head, "timeline_gt": tl_gt,
               "timeline_shuffled": tl_sh,
               "k_head": parse_k(tl_head), "k_gt": parse_k(tl_gt),
               "k_shuffled": parse_k(tl_sh) if tl_sh else None}
        for src in ("head", "gt", "shuffled"):
            k = rec.get(f"k_{src}")
            if k is None:
                continue
            rec[f"letter_{src}_clamped"] = letter_for_count(r["prompt"], max(1, min(3, k)))
            rec[f"letter_{src}_raw"] = letter_for_count(r["prompt"], k)
        recs.append(rec)
        print(f"[{i+1}/{len(rows)}] {Path(r['file']).name} gold={gold_k} "
              f"head={rec['k_head']} gt={rec['k_gt']} "
              f"shuf={rec['k_shuffled']}", flush=True)

    report = {"config": {k: v for k, v in vars(args).items() if k != "out"},
              "n": len(recs), "records": recs}
    print("\n== deterministic parser: count accuracy ==")
    for src in ("head", "gt", "shuffled"):
        sub = [r for r in recs if r.get(f"k_{src}") is not None]
        if not sub:
            continue
        exact = sum(1 for r in sub if r[f"k_{src}"] == r["gold_k"])
        clamp = sum(1 for r in sub
                    if max(1, min(3, r[f"k_{src}"])) == r["gold_k"])
        letters = sum(1 for r in sub
                      if r.get(f"letter_{src}_clamped") == r["gold_letter"])
        zeros = sum(1 for r in sub if r[f"k_{src}"] == 0)
        report[src] = {"n": len(sub), "count_exact": exact,
                       "count_clamped": clamp, "letter_acc": letters,
                       "zero_count": zeros}
        print(f"  {src:9s} n={len(sub):2d}  count {exact}/{len(sub)}  "
              f"clamped {clamp}/{len(sub)}  letter {letters}/{len(sub)}  "
              f"(k=0: {zeros})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("\n->", args.out)


if __name__ == "__main__":
    main()
