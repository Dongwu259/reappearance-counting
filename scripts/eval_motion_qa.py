#!/usr/bin/env python3
"""时序 QA 留验评测（统一流注入 + 解冻层恢复）：四类任务分项准确率。

用法：
  .venv/bin/python3 scripts/eval_motion_qa.py --ckpt results/unfz_run1/ckpt_final.pt \
      --out results/eval_motion_qa/unfz_run1
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_shim
video_shim.install()

from eval_tempcompass import parse_letter  # noqa: E402
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
          "capable of perceiving auditory and visual inputs, as well as generating text "
          "and speech.")
from src.fast_flow import FastFlowConnector  # noqa: E402
from src.unified_inject import extend_inputs, install_unified_fast_flow  # noqa: E402
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/motion_qa/manifest_eval.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--event-symbols", action="store_true",
                    help="A-arm1：count 族提示词附加头预测的每秒运动符号时间线")
    ap.add_argument("--event-symbols-gt", action="store_true",
                    help="A-arm1 oracle 变体：时间线用 GT episodes（检验符号输入"
                         "假设本身的上限；头质量另报）")
    ap.add_argument("--presence-head", default="results/presence_head.pt")
    ap.add_argument("--slot-cap", type=int, default=16,
                    help="时间线槽上限（真实视频长 clip 需放宽，如 50）")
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
    if ck.get("lora_cfg"):  # PEFT 检查点：挂适配器并载入（须在 llm 恢复之后）
        from src.lora import apply_lora, load_lora_state
        _cfg = ck["lora_cfg"]
        _nwrap = apply_lora(model, rank=_cfg["rank"], alpha=_cfg["alpha"],
                            dropout=_cfg["dropout"], targets=_cfg["targets"],
                            layers=_cfg["layers"])
        load_lora_state(model, ck["lora"])
        model.eval()  # 新模块默认 train()，须复位（否则 dropout 生效）
        print(f"已挂载 LoRA {_nwrap} 层（{len(ck['lora'])} 张量）")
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
            proxy = video  # 统一流模式下连接器自行解码缩放，代理可指向原片
            prompt = r["prompt"]
            if args.event_symbols and r.get("episodes"):
                from src.event_symbols import timeline_head, append_timeline
                prompt = append_timeline(
                    prompt, timeline_head(connector, args.presence_head, str(video),
                                          slot_cap=args.slot_cap))
            elif args.event_symbols_gt and r.get("episodes"):
                import subprocess as _sp
                from src.event_symbols import (timeline_gt, append_timeline,
                                               n_slots, probe_fps)
                _d = float(_sp.run(["ffprobe", "-v", "error", "-show_entries",
                                    "format=duration", "-of", "csv=p=0", str(video)],
                                   capture_output=True, text=True).stdout.strip())
                _V = n_slots(_d, probe_fps(str(video)), cap=args.slot_cap)
                prompt = append_timeline(
                    prompt, timeline_gt(r["episodes"], _V, _d))
            conv = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "video", "video": str(video)},
                    {"type": "text", "text": prompt}]},
            ]
            text = processor.apply_chat_template(conv, add_generation_prompt=True,
                                                 tokenize=False)
            try:
                audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
                inputs = processor(text=text, audio=audios, images=images, videos=videos,
                                   return_tensors="pt", padding=True, use_audio_in_video=True)
                layout = extend_inputs(inputs, state["video_pad_id"])
                state["proxy"] = str(proxy)
                state["layout"] = layout
                mm = {k: inputs[k].to("mps") for k in ("pixel_values_videos", "video_grid_thw",
                                                       "video_second_per_grid", "input_features",
                                                       "feature_attention_mask") if k in inputs}
                gk = {k: inputs[k].to("mps") for k in ("input_ids", "attention_mask")}
                gk.update(mm)
                with torch.no_grad():
                    gen = model.generate(**gk, max_new_tokens=24, do_sample=False)
                resp = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0]
            except Exception as e:
                print(f"[跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
                state["layout"] = None
                torch.mps.empty_cache()
                continue
            pred = parse_letter(resp.split("\nHuman")[0])
            rec = {"file": r["file"], "kind": r["kind"], "gold": r["answer"],
                   "pred": pred, "raw": resp.strip()[:30]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i+1}] {r['kind']} gold={r['answer']} pred={pred} ({resp.strip()[:16]!r})",
                  flush=True)
            torch.mps.empty_cache()

    recs = [json.loads(l) for l in recs_path.open()]
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["kind"]][1] += 1
        by[r["kind"]][0] += r["pred"] == r["gold"]
    summary = {"n": len(recs),
               "overall": round(sum(v[0] for v in by.values()) / max(1, len(recs)), 4),
               "by_kind": {k: {"acc": round(v[0] / max(1, v[1]), 3), "n": v[1]}
                           for k, v in sorted(by.items())},
               "pred_dist": dict(Counter(str(r["pred"]) for r in recs))}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n总体 {summary['overall']:.1%} | " +
          " ".join(f"{k} {v['acc']:.0%}(n={v['n']})" for k, v in summary["by_kind"].items()))
    uninstall()


if __name__ == "__main__":
    main()
