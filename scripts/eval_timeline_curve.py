#!/usr/bin/env python3
"""Timeline corruption / repair curves on REALCOUNT.

One capable reader (default: the 3-epoch sequence-disjoint oracle reader,
94.4% on GT timelines) is evaluated on controlled timeline variants:

  gt                     : sanity check, should reproduce ~17/18
  gt_flip_10..50         : GT with 10-50% of slots replaced by another symbol
  gt_jitter_p1/m1        : every transition marker moved one slot later/earlier
  gt_all_present         : all absent slots turned present ('.' -> '#')
  gt_no_transitions      : all transition markers removed ('|' -> '#')
  head                   : deployed presence-head timeline (baseline)
  head_patch_boundaries  : head + GT symbols in a +/-1 window around GT transitions
  head_patch_absences    : head + GT absent slots
  head_patch_both        : union of the two repairs
  head_gt_transitions    : exact GT transition positions, spurious head pipes removed

The script loads the 7B reader once and reuses the decoded video/audio tensors
across variants, so the marginal cost is one generation per variant.

Usage:
  .venv/bin/python3 scripts/eval_timeline_curve.py \
      --ckpt results/peft_lora_clean_seqdisj_e3/ckpt_final.pt \
      --out results/eval_timeline_curve/seqdisj_reader

Resumable: existing (file, variant) rows in records.jsonl are skipped.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_shim  # noqa: E402
video_shim.install()

from eval_tempcompass import parse_letter  # noqa: E402
from src.event_symbols import (SYM, append_timeline, n_slots, probe_fps,  # noqa: E402
                               timeline_gt, timeline_head)
from src.fast_flow import FastFlowConnector  # noqa: E402
from src.unified_inject import extend_inputs, install_unified_fast_flow  # noqa: E402
from transformers import (Qwen2_5OmniProcessor,  # noqa: E402
                          Qwen2_5OmniThinkerForConditionalGeneration)
from qwen_omni_utils import process_mm_info  # noqa: E402

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text "
          "and speech.")
SYM_REV = {v: k for k, v in SYM.items()}


def ff_duration(video: Path) -> float:
    import subprocess as sp
    out = sp.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                  "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
    return float(out)


def random_flips(tl: str, rate: float, seed: str) -> str:
    """Replace each slot with one of the other two symbols with probability rate."""
    rng = random.Random(seed)
    out = []
    for ch in tl:
        if rng.random() < rate:
            v = SYM_REV[ch]
            out.append(SYM[rng.choice([x for x in (0, 1, 2) if x != v])])
        else:
            out.append(ch)
    return "".join(out)


def jitter_transitions(tl: str, delta: int) -> str:
    """Move each transition marker by delta slots, skipping collisions."""
    arr = list(tl)
    for i, ch in enumerate(list(tl)):
        if ch != "|":
            continue
        j = i + delta
        if 0 <= j < len(arr) and arr[j] != "|":
            arr[i], arr[j] = arr[j], "|"
    return "".join(arr)


def drop_absences(tl: str, rate: float, seed: str) -> str:
    """Turn exactly round(rate * n_absent) randomly chosen '.' slots into '#'."""
    rng = random.Random(seed)
    idx = [i for i, ch in enumerate(tl) if ch == "."]
    k = int(rate * len(idx) + 0.5)
    drop = set(rng.sample(idx, k)) if k else set()
    return "".join("#" if i in drop else ch for i, ch in enumerate(tl))


def drop_transitions(tl: str, rate: float, seed: str) -> str:
    """Turn exactly round(rate * n_transitions) randomly chosen '|' into '#'."""
    rng = random.Random(seed)
    idx = [i for i, ch in enumerate(tl) if ch == "|"]
    k = int(rate * len(idx) + 0.5)
    drop = set(rng.sample(idx, k)) if k else set()
    return "".join("#" if i in drop else ch for i, ch in enumerate(tl))


def patch_boundaries(head: str, gt: str, w: int = 1) -> str:
    """Copy GT symbols in a +/-w window around every GT transition."""
    arr = list(head)
    for i, ch in enumerate(gt):
        if ch == "|":
            for j in range(max(0, i - w), min(len(arr), i + w + 1)):
                arr[j] = gt[j]
    return "".join(arr)


def patch_absences(head: str, gt: str) -> str:
    return "".join(g if g == "." else h for h, g in zip(head, gt))


def patch_both(head: str, gt: str) -> str:
    arr = list(head)
    near = set()
    for i, ch in enumerate(gt):
        if ch == "|":
            near.update(range(max(0, i - 1), min(len(arr), i + 2)))
    for i in range(len(arr)):
        if i in near or gt[i] == ".":
            arr[i] = gt[i]
    return "".join(arr)


def gt_transitions_only(head: str, gt: str) -> str:
    """Exact GT transition positions; remove spurious head pipes to '#'."""
    arr = list(head)
    for i, ch in enumerate(gt):
        if ch == "|":
            arr[i] = "|"
        elif arr[i] == "|":
            arr[i] = "#"
    return "".join(arr)


def boundary_pr(pred: str, gt: str, tol: int = 1):
    gt_idx = [i for i, ch in enumerate(gt) if ch == "|"]
    pr_idx = [i for i, ch in enumerate(pred) if ch == "|"]
    if not gt_idx and not pr_idx:
        return 1.0, 1.0, 1.0
    if not pr_idx:
        return 0.0, 0.0, 0.0
    if not gt_idx:
        return 0.0, 0.0, 0.0
    matched = sum(1 for i in pr_idx if any(abs(i - j) <= tol for j in gt_idx))
    p = matched / len(pr_idx)
    r = matched / len(gt_idx)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def absent_recall(pred: str, gt: str) -> float:
    idx = [i for i, ch in enumerate(gt) if ch == "."]
    if not idx:
        return 1.0
    return sum(1 for i in idx if pred[i] == ".") / len(idx)


def build_variants(gt: str, head: str, seed: str):
    """Return [(name, timeline), ...] in display order."""
    variants = [("gt", gt)]
    for pct in (10, 20, 30, 40, 50):
        variants.append((f"gt_flip_{pct:02d}",
                         random_flips(gt, pct / 100.0, f"{seed}:{pct}")))
    variants += [
        ("gt_jitter_p1", jitter_transitions(gt, +1)),
        ("gt_jitter_m1", jitter_transitions(gt, -1)),
        ("gt_all_present", gt.replace(".", "#")),
        ("gt_no_transitions", gt.replace("|", "#")),
    ]
    for pct in (25, 50, 75):
        variants.append((f"gt_drop_abs_{pct:02d}",
                         drop_absences(gt, pct / 100.0, f"{seed}:abs:{pct}")))
        variants.append((f"gt_drop_trans_{pct:02d}",
                         drop_transitions(gt, pct / 100.0, f"{seed}:trans:{pct}")))
    variants += [
        ("head", head),
        ("head_patch_boundaries", patch_boundaries(head, gt)),
        ("head_patch_absences", patch_absences(head, gt)),
        ("head_patch_both", patch_both(head, gt)),
        ("head_gt_transitions", gt_transitions_only(head, gt)),
    ]
    return [(n, t) for n, t in variants if len(t) == len(gt)]


def variant_meta(tl: str, gt: str):
    p, r, f = boundary_pr(tl, gt)
    return {
        "n_slots": len(gt),
        "slot_acc": round(sum(a == b for a, b in zip(tl, gt)) / max(1, len(gt)), 4),
        "n_diff": sum(a != b for a, b in zip(tl, gt)),
        "gt_transitions": gt.count("|"),
        "pred_transitions": tl.count("|"),
        "gt_absent": gt.count("."),
        "pred_absent": tl.count("."),
        "boundary_precision": round(p, 4),
        "boundary_recall": round(r, 4),
        "boundary_f1": round(f, 4),
        "absent_recall": round(absent_recall(tl, gt), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--ckpt", default="results/peft_lora_clean_seqdisj_e3/ckpt_final.pt")
    ap.add_argument("--presence-head", default="results/presence_head_real_v2.pt")
    ap.add_argument("--out", default="results/eval_timeline_curve/seqdisj_reader")
    ap.add_argument("--slot-cap", type=int, default=50)
    ap.add_argument("--samples", type=int, default=1,
                    help="self-consistency samples per clip (>1 uses sampling)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N clips")
    ap.add_argument("--variants", default="", help="comma-separated subset (default: all)")
    ap.add_argument("--timeline-json", default="",
                    help="optional {file: {variant: timeline}} JSON; bypasses built-in variants")
    ap.add_argument("--no-timeline", action="store_true",
                    help="control: ask the same question without appending any timeline")
    args = ap.parse_args()

    custom = json.load(open(args.timeline_json)) if args.timeline_json else {}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.manifest)]
    if args.limit:
        rows = rows[:args.limit]
    base = Path(args.manifest).resolve().parent.parent
    want = set(v.strip() for v in args.variants.split(",") if v.strip())

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="mps", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
    ck_args = ck.get("args", {})
    connector = FastFlowConnector(
        args.videomae, hidden_size=model.config.get_text_config().hidden_size,
        pool_mode=ck_args.get("pool", "uniform"),
        aux_head=ck_args.get("aux_head", False),
        diff_channel=ck_args.get("diff_channel", False))
    connector.load_state_dict(ck["connector"])
    connector.to("mps").eval()
    if "llm" in ck:
        _p = dict(model.model.layers.named_parameters())
        for _n, _t in ck["llm"].items():
            _p[_n].data.copy_(_t.to(_p[_n].device))
        print(f"已恢复解冻 LLM 层权重 {len(ck['llm'])} 张量")
    if ck.get("lora_cfg"):
        from src.lora import apply_lora, load_lora_state
        _cfg = ck["lora_cfg"]
        _nwrap = apply_lora(model, rank=_cfg["rank"], alpha=_cfg["alpha"],
                            dropout=_cfg["dropout"], targets=_cfg["targets"],
                            layers=_cfg["layers"])
        load_lora_state(model, ck["lora"])
        model.eval()
        print(f"已挂载 LoRA {_nwrap} 层（{len(ck['lora'])} 张量）")
    uninstall, state = install_unified_fast_flow(
        model, connector, lambda: state["proxy"], lambda: state["layout"])
    state["video_pad_id"] = processor.tokenizer.convert_tokens_to_ids("<|VIDEO|>")

    recs_path = out / "records.jsonl"
    done = set()
    if recs_path.exists():
        for l in recs_path.open():
            try:
                rec = json.loads(l)
                if rec.get("pred") is not None:
                    done.add((rec["file"], rec["variant"], rec.get("qid")))
            except (json.JSONDecodeError, KeyError):
                pass

    t0 = time.time()
    with recs_path.open("a") as f:
        for ci, r in enumerate(rows):
            video = base / r["file"]
            try:
                dur = ff_duration(video)
                V = n_slots(dur, probe_fps(str(video)), cap=args.slot_cap)
                gt = timeline_gt(r["episodes"], V, dur)
                head = timeline_head(connector, args.presence_head, str(video),
                                     device="mps", slot_cap=args.slot_cap)
            except Exception as e:
                print(f"[跳过 clip] {r['file']}: {type(e).__name__}: {e}", flush=True)
                continue
            if len(head) != len(gt):
                print(f"[跳过 clip] {r['file']}: length gt={len(gt)} head={len(head)}",
                      flush=True)
                continue
            if args.timeline_json:
                variants = list(custom.get(r["file"], {}).items())
            else:
                variants = build_variants(gt, head, f"{args.seed}:{r['file']}")
            if want:
                variants = [(n, t) for n, t in variants if n in want]
            if args.no_timeline:
                variants = [("no_timeline", gt)]
            variants = [(n, t) for n, t in variants
                        if (r["file"], n, r.get("qid")) not in done]
            if not variants:
                continue

            # Decode/process the media once; only the text prompt changes per variant.
            conv0 = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "video", "video": str(video)},
                    {"type": "text", "text": r["prompt"]}]},
            ]
            try:
                audios, images, videos = process_mm_info(conv0, use_audio_in_video=True)
            except Exception as e:
                print(f"[跳过媒体] {r['file']}: {type(e).__name__}: {e}", flush=True)
                continue

            for name, tl in variants:
                meta = variant_meta(tl, gt)
                prompt = (r["prompt"] if args.no_timeline else
                          append_timeline(r["prompt"], tl, dur=dur,
                                          fmt=os.environ.get("TIMELINE_FORMAT", "symbol")))
                conv = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [
                        {"type": "video", "video": str(video)},
                        {"type": "text", "text": prompt}]},
                ]
                try:
                    text = processor.apply_chat_template(conv, add_generation_prompt=True,
                                                         tokenize=False)
                    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                                       return_tensors="pt", padding=True,
                                       use_audio_in_video=True)
                    layout = extend_inputs(inputs, state["video_pad_id"])
                    state["proxy"] = str(video)
                    state["layout"] = layout
                    mm = {k: inputs[k].to("mps") for k in
                          ("pixel_values_videos", "video_grid_thw", "video_second_per_grid",
                           "input_features", "feature_attention_mask") if k in inputs}
                    gk = {k: inputs[k].to("mps") for k in ("input_ids", "attention_mask")}
                    gk.update(mm)
                    preds, raws = [], []
                    for _si in range(max(1, args.samples)):
                        with torch.no_grad():
                            kw = {"max_new_tokens": 24}
                            if args.samples > 1:
                                kw.update(do_sample=True, temperature=args.temperature,
                                          top_p=args.top_p)
                            else:
                                kw.update(do_sample=False)
                            gen = model.generate(**gk, **kw)
                            raw = processor.batch_decode(
                                gen[:, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)[0]
                        raws.append(raw.strip())
                        preds.append(parse_letter(raw.split("\nHuman")[0]))
                    valid = [p for p in preds if p]
                    pred = Counter(valid).most_common(1)[0][0] if valid else None
                    resp = raws[0] if len(raws) == 1 else " | ".join(raws)
                    rec = {"file": r["file"], "variant": name, "k": r.get("k"),
                           "qid": r.get("qid"),
                           "task_type": r.get("task_type"),
                           "gold": r["answer"], "pred": pred,
                           "raw": resp[:40], "timeline": tl,
                           "timeline_shown": not args.no_timeline,
                           "gt_timeline": gt, "dur": dur, **meta}
                    if args.samples > 1:
                        rec["sample_preds"] = preds
                except Exception as e:
                    print(f"[跳过] {r['file']} / {name}: {type(e).__name__}: {str(e)[:80]}",
                          flush=True)
                    state["layout"] = None
                    torch.mps.empty_cache()
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{ci+1}/{len(rows)}] {r['file'].split('/')[-1]:26s} "
                      f"{name:22s} gold={r['answer']} pred={pred} "
                      f"slot={meta['slot_acc']:.2f} bF1={meta['boundary_f1']:.2f} "
                      f"({resp.strip()[:12]!r})", flush=True)
                torch.mps.empty_cache()

            # Drop per-clip media before moving on.
            del audios, images, videos
            torch.mps.empty_cache()
            print(f"--- clip {ci+1}/{len(rows)} done, elapsed {time.time()-t0:.0f}s ---",
                  flush=True)

    # ---------- summaries ----------
    recs = []
    for l in recs_path.open():
        try:
            recs.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    valid = [r for r in recs if r.get("pred") is not None]
    by = defaultdict(list)
    for r in valid:
        by[r["variant"]].append(r)
    order = [n for n, _ in build_variants("", "", "x")] or sorted(by)
    order = [n for n in order if n in by] + [n for n in sorted(by) if n not in order]

    summary = {"n_clips": len(rows), "n_valid": len(valid),
               "no_timeline": bool(args.no_timeline), "variants": {}}
    lines = ["| variant | n | acc | k1 | k2 | k3 | slot_acc | bF1 | absent_recall |",
             "|---|---|---|---|---|---|---|---|---|"]
    if args.no_timeline:
        lines.insert(0, "> CONTROL: no timeline was appended; slot_acc/bF1/"
                        "absent_recall below are internal GT-vs-GT artifacts, "
                        "not model metrics.")
    for name in order:
        rs = by[name]
        acc = sum(r["pred"] == r["gold"] for r in rs) / max(1, len(rs))
        bk = {}
        for k in (1, 2, 3):
            kr = [r for r in rs if r.get("k") == k]
            if kr:
                bk[str(k)] = f"{sum(r['pred'] == r['gold'] for r in kr)}/{len(kr)}"
        entry = {
            "n": len(rs),
            "acc": round(acc, 4),
            "by_k": bk,
            "slot_acc": round(sum(r["slot_acc"] for r in rs) / max(1, len(rs)), 4),
            "boundary_f1": round(sum(r["boundary_f1"] for r in rs) / max(1, len(rs)), 4),
            "absent_recall": round(sum(r["absent_recall"] for r in rs) / max(1, len(rs)), 4),
            "pred_dist": dict(Counter(str(r["pred"]) for r in rs)),
        }
        summary["variants"][name] = entry
        lines.append(f"| {name} | {len(rs)} | {acc:.1%} | {bk.get('1','-')} | "
                     f"{bk.get('2','-')} | {bk.get('3','-')} | "
                     f"{entry['slot_acc']:.3f} | {entry['boundary_f1']:.3f} | "
                     f"{entry['absent_recall']:.3f} |")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    uninstall()


if __name__ == "__main__":
    main()
