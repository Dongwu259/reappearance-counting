#!/usr/bin/env python3
"""arm0 专用：episode 定位子任务评测（count_loc 行的 JSON 区间 vs GT）。

判据（对每次预测区间取与 GT 的最好匹配）：
  - recall：GT episode 被某预测区间覆盖 ≥50%（时间 IoU≥0.5 记命中）
  - precision：预测区间命中某 GT（防幻觉多报）
  - count_exact：预测区间数 == k
对照组：A-base/arm1 未训 loc 任务，应接近 0 命中（负控）。
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD / "scripts"))
sys.path.insert(0, str(CD))
import video_shim  # noqa: E402
video_shim.install()


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def parse_spans(text):
    """模型输出 → [[s,e],...]；容忍噪声（取第一个 JSON 数组，数字兜底）。"""
    m = re.search(r"\[\s*\[\s*[\d.]+\s*,\s*[\d.]+\s*\].*\]", text, re.S)
    if not m:
        pairs = re.findall(r"(\d+(?:\.\d+)?)\D+(\d+(?:\.\d+)?)", text)
        if len(pairs) >= 1:
            return [(float(a), float(b)) for a, b in pairs][:6]
        return []
    try:
        obj = json.loads(m.group(0))
        return [(float(s), float(e)) for s, e in obj if e > s][:6]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--manifest", default="data/count_v4/manifest_eval.jsonl")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    from src.fast_flow import FastFlowConnector
    from src.unified_inject import extend_inputs, install_unified_fast_flow
    from make_count_v4 import LOC_PROMPT   # 与训练同源同串

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.manifest)][:args.n]
    base = CD / "data"

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="mps", attn_implementation="sdpa").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
    ck_args = ck.get("args", {})
    connector = FastFlowConnector("models/videomae-base",
                                  hidden_size=model.config.get_text_config().hidden_size,
                                  pool_mode=ck_args.get("pool", "uniform"),
                                  aux_head=ck_args.get("aux_head", False),
                                  diff_channel=ck_args.get("diff_channel", False))
    connector.load_state_dict(ck["connector"])
    connector.to("mps").eval()
    if "llm" in ck:
        _p = dict(model.model.layers.named_parameters())
        for n, t in ck["llm"].items():
            _p[n].data.copy_(t.to(_p[n].device))

    uninstall, state = install_unified_fast_flow(
        model, connector, lambda: state["proxy"], lambda: state["layout"])
    state["video_pad_id"] = processor.tokenizer.convert_tokens_to_ids("<|VIDEO|>")

    recs = []
    for i, r in enumerate(rows):
        video = base / r["file"]
        conv = [{"role": "user", "content": [
            {"type": "video", "video": str(video)},
            {"type": "text", "text": LOC_PROMPT}]}]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        try:
            audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
            inputs = processor(text=text, audio=audios, images=images, videos=videos,
                               return_tensors="pt", padding=True, use_audio_in_video=True)
            layout = extend_inputs(inputs, state["video_pad_id"])
            state["proxy"] = str(video)
            state["layout"] = layout
            gk = {k: inputs[k].to("mps") for k in ("input_ids", "attention_mask")}
            gk.update({k: inputs[k].to("mps") for k in
                       ("pixel_values_videos", "video_grid_thw", "video_second_per_grid",
                        "input_features", "feature_attention_mask") if k in inputs})
            with torch.no_grad():
                gen = model.generate(**gk, max_new_tokens=120, do_sample=False)
            resp = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)[0].split("\nHuman")[0]
        except Exception as e:
            print(f"[跳过] {r['file']}: {e}", flush=True)
            state["layout"] = None
            torch.mps.empty_cache()
            continue
        pred = parse_spans(resp)
        gt = [(float(a), float(b)) for a, b in r["episodes"]]
        hit_gt = [any(iou(p, g) >= 0.5 for p in pred) for g in gt]
        prec = (sum(any(iou(p, g) >= 0.5 for g in gt) for p in pred) / len(pred)) if pred else 0.0
        recs.append({"file": r["file"], "kind": r["kind"], "k": r["k"],
                     "pred": pred, "gt": gt, "recall": sum(hit_gt) / len(gt),
                     "precision": prec, "count_exact": len(pred) == r["k"],
                     "raw": resp[:80]})
        print(f"[{i+1}/{len(rows)}] k={r['k']} pred={len(pred)}个 rec={recs[-1]['recall']:.0f} "
              f"{resp[:40]!r}", flush=True)
        torch.mps.empty_cache()
    uninstall()

    n = len(recs)
    summ = {"n": n,
            "recall": round(sum(r["recall"] for r in recs) / n, 3),
            "precision": round(sum(r["precision"] for r in recs) / n, 3),
            "count_exact": round(sum(r["count_exact"] for r in recs) / n, 3),
            "parsed_rate": round(sum(1 for r in recs if r["pred"]) / n, 3)}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    with (out / "records.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n=====", summ)


if __name__ == "__main__":
    main()
