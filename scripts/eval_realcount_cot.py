#!/usr/bin/env python3
"""R-CoT：列举-再计数 prompting 基线（REALCOUNT 18 题，arm2 读取器）。

问题：读出瓶颈能否被纯提示绕过？让模型先逐段输出可见时间区间再作答——
"数错了"与"事件结构没读出来"由此可分（列表还可与 GT episodes 比 IoU）。
用法：.venv/bin/python3 scripts/eval_realcount_cot.py \
    --ckpt results/arm2_run/ckpt_final.pt --out results/eval_realcount/rcot_arm2
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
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

TAIL = re.compile(r"Answer with the option's letter.*$", re.S)


def cot_prompt(p: str) -> str:
    base = TAIL.sub("", p).strip()
    return (base + "\n请先逐段列出该物体每次连续出现的时间区间（每次一行，"
            "格式如：第1次 6.9-8.4秒；若全程未出现只写：无）。"
            "列完后另起一行，输出：答案：X（X 为 A、B 或 C）。")


def parse_cot(text: str):
    m = re.findall(r"答案[:：]\s*([A-Ca-c])", text)
    if m:
        return m[-1].upper()
    ms = re.findall(r"\b([A-Ca-c])\b", text)
    return ms[-1].upper() if ms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.manifest)]
    base = Path(args.manifest).resolve().parent.parent  # data/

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
        print(f"已恢复解冻 LLM 层权重 {len(ck['llm'])} 张量")
    uninstall, state = install_unified_fast_flow(
        model, connector, lambda: state["proxy"], lambda: state["layout"])
    state["video_pad_id"] = processor.tokenizer.convert_tokens_to_ids("<|VIDEO|>")

    recs_path = out / "records.jsonl"
    done = set()
    if recs_path.exists():
        for l in recs_path.open():
            try:
                done.add(json.loads(l)["file"])
            except (json.JSONDecodeError, KeyError):
                pass
    with recs_path.open("a") as f:
        for i, r in enumerate([x for x in rows if x["file"] not in done]):
            video = base / r["file"]
            conv = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "video", "video": str(video)},
                    {"type": "text", "text": cot_prompt(r["prompt"])}]},
            ]
            text = processor.apply_chat_template(conv, add_generation_prompt=True,
                                                 tokenize=False)
            try:
                audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
                inputs = processor(text=text, audio=audios, images=images, videos=videos,
                                   return_tensors="pt", padding=True, use_audio_in_video=True)
                layout = extend_inputs(inputs, state["video_pad_id"])
                state["proxy"] = str(video)
                state["layout"] = layout
                mm = {k: inputs[k].to("mps") for k in ("pixel_values_videos", "video_grid_thw",
                                                       "video_second_per_grid", "input_features",
                                                       "feature_attention_mask") if k in inputs}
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
            resp = resp.split("\nHuman")[0]
            pred = parse_cot(resp)
            rec = {"file": r["file"], "kind": r["kind"], "gold": r["answer"],
                   "pred": pred, "k": r["k"], "episodes": r["episodes"],
                   "raw": resp.strip()[:400]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i+1}] gold={r['answer']} pred={pred} k={r['k']} "
                  f"({resp.strip()[:60].replace(chr(10), ' / ')!r})", flush=True)
            torch.mps.empty_cache()

    recs = [json.loads(l) for l in recs_path.open()]
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        by["count_real"][1] += 1
        by["count_real"][0] += r["pred"] == r["gold"]
    summary = {"n": len(recs),
               "overall": round(sum(v[0] for v in by.values()) / max(1, len(recs)), 4),
               "by_kind": {k: {"acc": round(v[0] / max(1, v[1]), 3), "n": v[1]}
                           for k, v in sorted(by.items())},
               "pred_dist": dict(Counter(str(r["pred"]) for r in recs))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n总体 {summary['overall']:.1%} | pred {summary['pred_dist']}")
    uninstall()


if __name__ == "__main__":
    main()
