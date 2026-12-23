#!/usr/bin/env python3
"""R-zero-30B：Qwen3-Omni-30B-A3B-Instruct-4bit（MLX）零样本跑 REALCOUNT 18 题。

工程约定沿 eval_omni30b_zeroshot：apply_chat_template、显式 fps=2、回显检测。
用法：python3 scripts/eval_realcount_30b.py --out results/eval_realcount/rzero_30b
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
SNAP = str(next(Path.home().glob(
    ".cache/huggingface/hub/models--mlx-community--Qwen3-Omni-30B-A3B-Instruct-4bit/"
    "snapshots/*/")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--out", default="results/eval_realcount/rzero_30b")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--event-symbols-gt", action="store_true",
                    help="oracle 变体：提示词附加 GT episodes 的符号时间线"
                         "（与 rsym_oracle_arm2 同口径，cap 默认 16）")
    ap.add_argument("--slot-cap", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(CD / args.manifest)]
    recs_path = out / "records.jsonl"
    done = set()
    if recs_path.exists():
        for l in recs_path.open():
            try:
                done.add(json.loads(l)["file"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [r for r in rows if r["file"] not in done]
    print(f"待跑 {len(todo)}/{len(rows)}")

    from mlx_vlm import generate, load
    from mlx_vlm.sample_utils import make_sampler
    t0 = time.time()
    model, processor = load(SNAP)
    sampler = make_sampler(temp=0.0)
    print(f"[30B] 模型就绪 {time.time()-t0:.0f}s", flush=True)

    LETTER_RE = re.compile(r"\b([A-Ca-c])\b")
    with recs_path.open("a") as f:
        for i, r in enumerate(todo):
            video = str(CD / "data" / r["file"])
            prompt = r["prompt"]
            if args.event_symbols_gt and r.get("episodes"):
                import subprocess as _sp
                from src.event_symbols import (timeline_gt, append_timeline,
                                               n_slots, probe_fps)
                _d = float(_sp.run(["ffprobe", "-v", "error", "-show_entries",
                                    "format=duration", "-of", "csv=p=0", video],
                                   capture_output=True, text=True).stdout.strip())
                _V = n_slots(_d, probe_fps(video), cap=args.slot_cap)
                prompt = append_timeline(prompt, timeline_gt(r["episodes"], _V, _d))
            msg = [{"role": "user", "content": [
                {"type": "video"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(msg, add_generation_prompt=True,
                                                 tokenize=False)
            try:
                resp = generate(model, processor, prompt=text, video=[video],
                                fps=args.fps, max_tokens=16, sampler=sampler).text
                resp = resp.split("\nHuman")[0].strip()
                m = LETTER_RE.search(resp)
                pred = m.group(1).upper() if m else None
            except Exception as e:
                print(f"[跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
                continue
            ok = pred == r["answer"]
            f.write(json.dumps({"file": r["file"], "kind": r["kind"], "gold": r["answer"],
                                "pred": pred, "k": r["k"], "raw": resp[:30]},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(todo)}] {Path(video).name} k={r['k']} "
                  f"gold={r['answer']} pred={pred} ({resp[:14]!r})", flush=True)

    recs = [json.loads(l) for l in recs_path.open()]
    by_k = {}
    for r in recs:
        by_k.setdefault(r["k"], [0, 0])
        by_k[r["k"]][1] += 1
        by_k[r["k"]][0] += r["pred"] == r["gold"]
    summary = {"n": len(recs),
               "overall": round(sum(1 for r in recs if r["pred"] == r["gold"])
                                / max(1, len(recs)), 4),
               "by_k": {k: {"acc": round(v[0] / max(1, v[1]), 3), "n": v[1]}
                        for k, v in sorted(by_k.items())},
               "pred_dist": dict(Counter(str(r["pred"]) for r in recs))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
