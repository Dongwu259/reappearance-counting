#!/usr/bin/env python3
"""M0 转场批量评测：Qwen2.5-Omni-7B @ MPS 对合成转场数据集的结构化评测。

用法：
    source scripts/env.sh
    .venv/bin/python3 scripts/eval_transitions.py \
        --manifest data/synth_transitions/manifest.jsonl --per-type 8

输出：
    results/eval_transitions/<时间戳>/config.json   实验配置
    results/eval_transitions/<时间戳>/records.jsonl  每样本的预测与指标（增量写入，可断点续跑）
    results/eval_transitions/<时间戳>/summary.json   汇总指标

指标：
    - type_acc        转场类型完全正确率
    - detect_rate     报告了转场（非 none/未解析）的比例
    - soft_detect     软转场样本被判为"非硬切转场"的比例（核心痛点指标）
    - ts_given_rate   给出时间戳的比例
    - start_err_s     时间戳误差（|预测起点-真值起点|，中位数/均值）
    - format_fail     无法解析出答案的比例
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_shim  # noqa: E402
video_shim.install()

from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402

TYPES = ["hardcut", "fade", "wipeleft", "circleopen", "slideleft",
         "fadewhite", "fadeblack", "zoomin", "dissolve"]
SOFT = set(TYPES) - {"hardcut"}

# 中英关键词 → 规范类型（JSON 解析失败时的兜底）
KEYWORDS = {
    "hardcut": ["hardcut", "hard cut", "硬切", "直接切换", "跳切"],
    "fade": ["fade", "叠化", "交叉淡化", "淡入淡出", "dissolve to"],  # 注意与 dissolve 的区分靠 JSON
    "wipeleft": ["wipeleft", "wipe", "划像", "擦除"],
    "circleopen": ["circleopen", "circle", "圆形"],
    "slideleft": ["slideleft", "slide", "滑动", "甩"],
    "fadewhite": ["fadewhite", "白闪", "white flash"],
    "fadeblack": ["fadeblack", "黑闪", "black"],
    "zoomin": ["zoomin", "zoom", "变焦", "推近"],
    "dissolve": ["dissolve", "溶解", "像素"],
}

PROMPT = (
    "Watch the video and identify the camera transition (scene change effect) in it. "
    "Respond with ONLY one JSON object, no other text:\n"
    '{"transition": "<one of: hardcut, fade, wipeleft, circleopen, slideleft, '
    'fadewhite, fadeblack, zoomin, dissolve, none>", "start": <start seconds>, "end": <end seconds>}\n'
    "If there is no transition, output {\"transition\": \"none\", \"start\": null, \"end\": null}. "
    "请观看视频判断镜头转场的类型和发生时间，只输出 JSON。"
)

SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def clean(text: str) -> str:
    """截断 thinker-only 生成的尾部退化（\\nHuman 重复等）。"""
    for stopper in ["\nHuman", "\n\nHuman", "<|im_end|>", "\n助手", "\nAssistant"]:
        idx = text.find(stopper)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def parse_answer(text: str):
    """返回 (type, start, end)；解析不出 type 时返回 ('unparsed', None, None)。"""
    pred_type, start, end = "unparsed", None, None
    low = text.lower()
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            t = str(obj.get("transition", "")).strip().lower()
            if t in TYPES or t == "none":
                pred_type = t
            def _num(v):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
            start, end = _num(obj.get("start")), _num(obj.get("end"))
        except json.JSONDecodeError:
            pass
    if pred_type == "unparsed":  # 关键词兜底
        for t, kws in KEYWORDS.items():
            if any(k in low for k in kws):
                pred_type = t
                break
        if pred_type == "unparsed" and ("none" in low or "无转场" in text or "没有转场" in text):
            pred_type = "none"
    if start is None:  # 数字兜底："3.5秒" / "3.5s"
        nums = re.findall(r"(\d+(?:\.\d+)?)\s*(?:秒|s\b|second)", low if pred_type else text)
        if len(nums) >= 1:
            start = float(nums[0])
        if len(nums) >= 2:
            end = float(nums[1])
    return pred_type, start, end


def load_manifest(path: str, per_type: int, seed: int = 42):
    rows = [json.loads(l) for l in open(path)]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["transition"]["type"]].append(r)
    random.seed(seed)
    picked = []
    for t, items in sorted(by_type.items()):
        random.shuffle(items)
        picked.extend(items[:per_type])
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/synth_transitions/manifest.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--out", default=None, help="结果目录，默认 results/eval_transitions/<时间戳>")
    args = ap.parse_args()

    out = Path(args.out or f"results/eval_transitions/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"
    (out / "config.json").write_text(json.dumps({
        "model": args.model, "prompt": PROMPT, "per_type": args.per_type,
        "max_new_tokens": args.max_new_tokens, "dtype": "bf16", "device": "mps",
        "attn": "sdpa", "route": "Qwen2_5OmniThinkerForConditionalGeneration",
    }, ensure_ascii=False, indent=2))

    samples = load_manifest(args.manifest, args.per_type)
    done = set()
    if records_path.exists():
        for l in records_path.open():
            try:
                done.add(json.loads(l)["file"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [s for s in samples if s["file"] not in done]
    print(f"样本 {len(samples)} 个，已完成 {len(done)}，待跑 {len(todo)} → {out}")

    if todo:
        processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="mps", attn_implementation="sdpa")
        model.eval()

    for i, s in enumerate(todo):
        t0 = time.time()
        # manifest 的 file 字段相对 data/ 目录（make_transition_clips.py 的约定）
        media = Path(args.manifest).resolve().parent.parent / s["file"]
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [
                {"type": "video", "video": str(media)},
                {"type": "text", "text": PROMPT}]},
        ]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
        inputs = processor(text=text, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=True)
        inputs = inputs.to(model.device).to(model.dtype)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        resp = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0]
        resp_clean = clean(resp)
        pred_type, p_start, p_end = parse_answer(resp_clean)

        gt = s["transition"]
        rec = {
            "file": s["file"], "gt_type": gt["type"], "gt_start": gt["start_s"], "gt_end": gt["end_s"],
            "pred_type": pred_type, "pred_start": p_start, "pred_end": p_end,
            "type_correct": pred_type == gt["type"],
            "detected": pred_type not in ("none", "unparsed"),
            "ts_given": p_start is not None,
            "response_raw_tail": resp_clean[-120:],
            "elapsed_s": round(time.time() - t0, 1),
        }
        rec["start_err_s"] = abs(p_start - gt["start_s"]) if p_start is not None else None
        with records_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i+1}/{len(todo)}] {Path(s['file']).name}: gt={gt['type']}@{gt['start_s']}s "
              f"pred={pred_type}@{p_start} ({rec['elapsed_s']}s)")
        torch.mps.empty_cache()

    summarize(out)
    print(f"\n汇总已写入 {out/'summary.json'}")


def summarize(out: Path):
    recs = [json.loads(l) for l in (out / "records.jsonl").open()]
    if not recs:
        return
    errs = [r["start_err_s"] for r in recs if r["start_err_s"] is not None]
    errs_sorted = sorted(errs)
    soft = [r for r in recs if r["gt_type"] in SOFT]
    summary = {
        "n": len(recs),
        "type_acc": sum(r["type_correct"] for r in recs) / len(recs),
        "detect_rate": sum(r["detected"] for r in recs) / len(recs),
        "format_fail": sum(r["pred_type"] == "unparsed" for r in recs) / len(recs),
        "ts_given_rate": sum(r["ts_given"] for r in recs) / len(recs),
        "ts_given_rate_soft": (sum(r["ts_given"] for r in soft) / len(soft)) if soft else None,
        "soft_judged_as_soft": (sum(r["pred_type"] in SOFT for r in soft) / len(soft)) if soft else None,
        "start_err_median_s": errs_sorted[len(errs_sorted)//2] if errs else None,
        "start_err_mean_s": (sum(errs)/len(errs)) if errs else None,
        "avg_elapsed_s": sum(r["elapsed_s"] for r in recs) / len(recs),
        "by_type": {},
    }
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["gt_type"]].append(r)
    for t, items in sorted(by_type.items()):
        summary["by_type"][t] = {
            "n": len(items),
            "type_acc": sum(r["type_correct"] for r in items) / len(items),
            "detected": sum(r["detected"] for r in items) / len(items),
            "ts_given": sum(r["ts_given"] for r in items) / len(items),
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
