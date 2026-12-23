#!/usr/bin/env python3
"""研究 c 的定位质量评测：让模型对 REALCOUNT 评测 clip 直接输出 episode JSON，
与人工验证过的 GT episodes 比 k 匹配 / IoU 召回。

用法：
  .venv/bin/python3 scripts/eval_realcount_loc.py \
      --ckpt results/loc_real143/ckpt_final.pt --out results/eval_realcount/loc_real143_loc
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_shim
video_shim.install()

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text "
          "and speech.")
from src.fast_flow import FastFlowConnector  # noqa: E402
from src.unified_inject import extend_inputs, install_unified_fast_flow  # noqa: E402
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402

ARR = re.compile(r"\[\s*\[.*?\]\s*\]", re.S)


def parse_arr(text):
    m = ARR.search(text)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
        return [[float(a), float(b)] for a, b in v if float(b) > float(a)]
    except Exception:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(0))]
        return [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def metrics(pred, gt, thr=0.5):
    used, matched = set(), 0
    for p in pred:
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(p, g)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= thr:
            used.add(bj)
            matched += 1
    return matched, len(pred), len(gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=96)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.manifest)]
    base = Path(args.manifest).resolve().parent.parent

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="mps", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
    ck_args = ck.get("args", {})
    connector = FastFlowConnector(args.videomae,
                                  hidden_size=model.config.get_text_config().hidden_size,
                                  pool_mode=ck_args.get("pool", "uniform"),
                                  aux_head=ck_args.get("aux_head", False),
                                  diff_channel=ck_args.get("diff_channel", False))
    connector.load_state_dict(ck["connector"])
    connector.to("mps").eval()
    if "llm" in ck:
        _p = dict(model.model.layers.named_parameters())
        for _n, _t in ck["llm"].items():
            _p[_n].data.copy_(_t.to(_p[_n].device))
    if ck.get("lora_cfg"):
        from src.lora import apply_lora, load_lora_state
        cfg = ck["lora_cfg"]
        apply_lora(model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                   targets=cfg["targets"], layers=cfg["layers"])
        load_lora_state(model, ck["lora"])
        model.eval()
    uninstall, state = install_unified_fast_flow(
        model, connector, lambda: state["proxy"], lambda: state["layout"])
    state["video_pad_id"] = processor.tokenizer.convert_tokens_to_ids("<|VIDEO|>")

    recs_path = out / "records.jsonl"
    with recs_path.open("w") as f:
        for i, r in enumerate(rows):
            video = base / r["file"]
            prompt = (f"视频中{r['class']}每次出现的起止时间分别是多少秒"
                      f"（离开画面后再次出现算新的一次）？只输出 JSON 数组，"
                      f"例如一次出现从第1.0秒到第3.0秒输出 [[1.0, 3.0]]。")
            conv = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "video", "video": str(video)},
                    {"type": "text", "text": prompt}]},
            ]
            text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            try:
                audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
                inputs = processor(text=text, audio=audios, images=images, videos=videos,
                                   return_tensors="pt", padding=True, use_audio_in_video=True)
                layout = extend_inputs(inputs, state["video_pad_id"])
                state["proxy"] = str(video)
                state["layout"] = layout
                mm = {k: inputs[k].to("mps") for k in (
                    "pixel_values_videos", "video_grid_thw", "video_second_per_grid",
                    "input_features", "feature_attention_mask") if k in inputs}
                gk = {k: inputs[k].to("mps") for k in ("input_ids", "attention_mask")}
                gk.update(mm)
                with torch.no_grad():
                    gen = model.generate(**gk, max_new_tokens=args.max_new, do_sample=False)
                resp = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0]
            except Exception as e:
                print(f"[跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
                state["layout"] = None
                torch.mps.empty_cache()
                continue
            pred = parse_arr(resp.split("\nHuman")[0]) or []
            mm_, np_, ng_ = metrics(pred, r["episodes"])
            rec = {"file": r["file"], "gold_k": r["k"], "pred_k": len(pred),
                   "k_match": int(len(pred) == r["k"]), "matched": mm_,
                   "pred": pred, "gold": r["episodes"], "raw": resp.strip()[:120]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i+1}/{len(rows)}] k {r['k']}→{len(pred)} 匹配 {mm_} "
                  f"({resp.strip()[:40]!r})", flush=True)
            torch.mps.empty_cache()

    recs = [json.loads(l) for l in recs_path.open()]
    tp = sum(r["matched"] for r in recs)
    fp = sum(max(0, r["pred_k"] - r["matched"]) for r in recs)
    fn = sum(r["gold_k"] - r["matched"] for r in recs)
    summary = {"n": len(recs),
               "k_match": round(sum(r["k_match"] for r in recs) / max(1, len(recs)), 3),
               "recall_iou50": round(tp / max(1, tp + fn), 3),
               "precision_iou50": round(tp / max(1, tp + fp), 3),
               "parseable": sum(1 for r in recs if r["pred_k"] > 0)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))
    uninstall()


if __name__ == "__main__":
    main()
