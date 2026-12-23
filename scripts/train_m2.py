#!/usr/bin/env python3
"""M2-1 训练：统一 token 流 SFT（单视频 + 虚拟帧行）。

与 train_m1 的区别：样本只含原始视频（单 <video>），虚拟行经 extend_inputs
混排，快流特征经 install_unified_fast_flow 注入——模型在"同一双眼睛"里读运动。
连接器可从 M1/链式微调检查点热启动（--init-ckpt，权重共享，每窗复用）。

用法：
  source scripts/env.sh
  .venv/bin/python3 scripts/train_m2.py --manifest data/chain_m2/manifest_train_core.jsonl \
      --out results/m2_unified_run1 --pool grid --aux-head --diff-channel \
      --init-ckpt results/chain_ft_run1/ckpt_final.pt
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_shim
video_shim.install()

from eval_transitions import PROMPT, SYSTEM, TYPES  # noqa: E402
from src.fast_flow import FastFlowConnector  # noqa: E402
from src.unified_inject import extend_inputs, install_unified_fast_flow  # noqa: E402
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor  # noqa: E402
from qwen_omni_utils import process_mm_info  # noqa: E402


def answer_of(row) -> str:
    if row.get("task") == "general":     # 自蒸馏行：答案即目标
        return row["answer"]
    t = row["transition"]
    # 键名必须与 eval_transitions.parse_answer 一致（transition/start/end）
    return json.dumps({"transition": t["type"],
                       "start": round(t["start_s"], 2),
                       "end": round(t["end_s"], 2)}, ensure_ascii=False)


def build_sample(processor, tokenizer, row, base: Path, video_pad_id: int, window_s: float,
                 no_fast_flow: bool = False, event_symbols: bool = False,
                 symbol_flip_p: float = 0.0, sym_rng=None, timeline_fn=None):
    video = base / row["file"]
    proxy = base / Path(row["file"].replace("/clips/", "/proxies/")).with_suffix(".mp4")
    if not proxy.exists():  # 无代理目录的数据集（如 motion_qa）：连接器自行解码缩放
        proxy = video
    conv = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video)},
            {"type": "text", "text": row.get("prompt", PROMPT)}]},
    ]
    if event_symbols and row.get("episodes") and timeline_fn is not None:
        # A-arm1/3：时间线注入（gt+噪声 或 头预测，由 timeline_fn 闭包决定）
        from src.event_symbols import append_timeline
        prompt = append_timeline(row["prompt"], timeline_fn(row, video))
        conv[1]["content"][1]["text"] = prompt
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=True)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors="pt", padding=True, use_audio_in_video=True)
    # T1 训练期无快流臂：不扩展虚拟行——纯慢流 SFT（连接器不前向、不训练，
    # 权重由 init 捐赠原样带入 ckpt，供"验有"交叉评测用）
    layout = None if no_fast_flow else extend_inputs(inputs, video_pad_id, window_s=window_s)

    answer_ids = tokenizer(answer_of(row), add_special_tokens=False)["input_ids"]
    im_end = tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
    ans = answer_ids + im_end
    ids = torch.cat([inputs["input_ids"], torch.tensor([ans])], dim=1)
    attn = torch.cat([inputs["attention_mask"], torch.ones(1, len(ans), dtype=torch.long)], dim=1)
    labels = torch.full_like(ids, -100)
    labels[:, -len(ans):] = torch.tensor([ans])
    inputs["input_ids"] = ids
    inputs["attention_mask"] = attn
    inputs["labels"] = labels
    return inputs, layout, str(proxy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/chain_m2/manifest_train_core.jsonl")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--unfreeze-blocks", type=int, default=0)
    ap.add_argument("--pool", default="grid", choices=["grid", "uniform"])
    ap.add_argument("--aux-head", action="store_true")
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--diff-channel", action="store_true")
    ap.add_argument("--lr-fresh", type=float, default=5e-4)
    ap.add_argument("--window-s", type=float, default=4.0)
    ap.add_argument("--init-ckpt", default=None, help="热启动：加载已有连接器权重")
    ap.add_argument("--unfreeze-llm", type=int, default=0,
                    help="解冻 Thinker 语言模型顶部 N 层（攻片段级精细理解）")
    ap.add_argument("--lr-llm", type=float, default=1e-5)
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="PEFT：给 LLM 线性层挂 LoRA（0=关闭）；配合 --freeze-connector "
                         "即为纯读取器适配")
    ap.add_argument("--lora-alpha", type=float, default=None, help="默认 2×rank")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", choices=["attn", "attn_mlp"], default="attn")
    ap.add_argument("--lora-layers", type=int, default=0, help="0=全部层，N=顶部 N 层")
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--freeze-connector", action="store_true",
                    help="PEFT：连接器只读（适配全部落在 LoRA 上）")
    ap.add_argument("--save-llm-top", type=int, default=0,
                    help="检查点内携带顶部 N 层权重（默认=unfreeze-llm）")
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--event-symbols", action="store_true",
                    help="A-arm1：count 族（有 episodes 的行）提示词附加每秒运动"
                         "符号时间线（GT+翻转噪声）；评测侧用头预测（eval_motion_qa）")
    ap.add_argument("--symbol-flip-p", type=float, default=0.1)
    ap.add_argument("--symbol-slot-cap", type=int, default=16,
                    help="GT 时间线槽上限（真实长 clip 用 50，与评测 --slot-cap 对齐）")
    ap.add_argument("--presence-head", default="results/presence_head.pt")
    ap.add_argument("--symbols-source", choices=["gt", "head"], default="gt",
                    help="时间线来源：gt=构造即知+翻转噪声；head=presence 头预测"
                         "（分布自匹配，arm3：头错误是簇加倍/缺簇而非随机翻转）")
    ap.add_argument("--no-fast-flow", action="store_true",
                    help="T1 训练期无快流臂：不注入虚拟行，纯慢流 SFT"
                         "（连接器不前向不训练，权重由 init 捐赠带入 ckpt）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=0,
                    help="每 N 步保存 ckpt_stepN.pt 快照（学习曲线用；0=关闭）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 自动续训：未显式指定 init 时，若本输出目录已有周期检查点则热启动
    # （守卫脚本崩溃重拉场景；ckpt_latest 含解冻层权重）
    if args.init_ckpt is None:
        _latest = out / "ckpt_latest.pt"
        if _latest.exists():
            args.init_ckpt = str(_latest)
            print(f"[自动续训] 检测到 {_latest.name}，热启动")
    rows = [json.loads(l) for l in open(args.manifest)]
    base = Path(args.manifest).resolve().parent.parent
    print(f"样本 {len(rows)}，输出 {out}")

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="mps", attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    # 解冻语言模型顶部 N 层（攻片段级精细理解）
    if args.unfreeze_llm > 0:
        for blk in list(model.model.layers)[-args.unfreeze_llm:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        print(f"解冻 LLM 顶部 {args.unfreeze_llm} 层 "
              f"({sum(p.numel() for p in model.model.layers[-args.unfreeze_llm:].parameters())/1e9:.2f}B 参数)")
    # 梯度检查点只在 train() 下生效（M1 踩坑：先 eval() 会静默失效并 OOM）
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    connector = FastFlowConnector(args.videomae,
                                  hidden_size=model.config.get_text_config().hidden_size,
                                  unfreeze_blocks=args.unfreeze_blocks,
                                  pool_mode=args.pool,
                                  aux_head=args.aux_head,
                                  diff_channel=args.diff_channel).to("mps")
    resume = {"step": 0, "epoch": 0, "cursor": None}
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="mps", weights_only=True)
        connector.load_state_dict(ck["connector"])
        print(f"热启动自已加载（捐赠者 step={ck.get('step')}，本轮从 0 计）")
        # 游标续训：仅当同清单同行数（本输出目录的真续训）才继承数据位置与步数；
        # 跨轮捐赠初始化（init 自上一轮 ckpt_final）必须从 step 0 起算
        if (ck.get("cursor") is not None
                and ck.get("manifest") == str(args.manifest)
                and ck.get("n_rows") == len(rows)):
            resume["cursor"] = ck["cursor"]
            resume["epoch"] = ck.get("epoch", 0)
            resume["step"] = int(ck.get("step", 0))
            print(f"[游标续训] epoch={resume['epoch']} 游标={resume['cursor']} "
                  f"步数={resume['step']}（跳过已训 {resume['cursor']} 行）")
        elif ck.get("cursor") is not None:
            print("[游标续训] 清单/行数不匹配 → 捐赠初始化，step 从 0 起")
        if "llm" in ck:  # 解冻层权重热启动（unfz 检查点续训）
            _p = dict(model.model.layers.named_parameters())
            for _n, _t in ck["llm"].items():
                _p[_n].data.copy_(_t.to(_p[_n].device))
            print(f"热启动含解冻层 {len(ck['llm'])} 张量")
    # PEFT（2026-10-18）：恢复完基座权重组后挂 LoRA——顺序不可反，
    # 否则 named_parameters 名字变成 q_proj.base.weight，llm 张量对不上
    lora_params = []
    if args.lora_rank > 0:
        from src.lora import apply_lora, load_lora_state, lora_named_parameters
        alpha = args.lora_alpha if args.lora_alpha is not None else 2.0 * args.lora_rank
        n_wrapped = apply_lora(model, rank=args.lora_rank, alpha=alpha,
                               dropout=args.lora_dropout, targets=args.lora_targets,
                               layers=args.lora_layers)
        lora_params = [p for _, p in lora_named_parameters(model)]
        if args.init_ckpt and "lora" in ck:
            load_lora_state(model, ck["lora"])
            print(f"[LoRA] 热启动适配器 {len(ck['lora'])} 张量")
        print(f"[LoRA] 挂载 {n_wrapped} 个线性层 r={args.lora_rank} "
              f"alpha={alpha} targets={args.lora_targets} "
              f"layers={args.lora_layers or 'all'}（{sum(p.numel() for p in lora_params)/1e6:.1f}M 参数）")
    if args.freeze_connector:
        for p in connector.parameters():
            p.requires_grad_(False)
        print("[PEFT] 连接器只读")
    llm_params = ([p for p in model.model.layers[-args.unfreeze_llm:].parameters()]
                  if args.unfreeze_llm > 0 else [])
    if args.no_fast_flow:
        trainable = llm_params + lora_params
        uninstall, state = lambda: None, {"proxy": None, "layout": None}
    else:
        trainable = ([p for p in connector.parameters() if p.requires_grad]
                     + llm_params + lora_params)
        uninstall, state = install_unified_fast_flow(
            model, connector, lambda: state["proxy"], lambda: state["layout"])
    print(f"可训练参数: 连接器 {sum(p.numel() for p in connector.parameters() if p.requires_grad and not args.no_fast_flow)/1e6:.1f}M"
          + (f" + LLM {sum(p.numel() for p in llm_params)/1e9:.2f}B" if args.unfreeze_llm > 0 else "")
          + (f" + LoRA {sum(p.numel() for p in lora_params)/1e6:.1f}M" if lora_params else "")
          + ("  [T1 无快流：连接器退出训练]" if args.no_fast_flow else ""))
    video_pad_id = tokenizer.convert_tokens_to_ids("<|VIDEO|>")
    sym_rng = random.Random(4321)  # 事件符号翻转噪声（训练期）
    timeline_fn = None
    if args.event_symbols:
        if args.symbols_source == "head":
            from src.event_symbols import timeline_head as _th

            def timeline_fn(row, video):
                return _th(connector, args.presence_head, str(video))
        else:
            import subprocess as _sp
            from src.event_symbols import timeline_gt as _tg, n_slots as _ns

            def timeline_fn(row, video):
                _d = float(_sp.run(["ffprobe", "-v", "error", "-show_entries",
                                    "format=duration", "-of", "csv=p=0", str(video)],
                                   capture_output=True, text=True).stdout.strip())
                return _tg(row["episodes"], _ns(_d, cap=args.symbol_slot_cap), _d,
                           rng=sym_rng, flip_p=args.symbol_flip_p)

    fresh = [p for n, p in connector.named_parameters()
             if p.requires_grad and any(k in n for k in ("type_head", "diff_net", "diff_gate"))]
    adapted = [p for p in connector.parameters()
               if p.requires_grad and all(id(p) != id(f) for f in fresh)]
    groups = ([{"params": adapted, "lr": args.lr},
               {"params": fresh, "lr": args.lr_fresh}] if not args.no_fast_flow else [])
    if llm_params:
        groups.append({"params": llm_params, "lr": args.lr_llm})
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lr_lora})
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    total_steps = args.smoke_steps or len(rows) * args.epochs
    WARMUP = 20

    def lr_lambda(s):
        if s < WARMUP:
            return s / WARMUP
        return max(0.05, 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(total_steps - WARMUP, 1))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def pack_ckpt(_step, _pos, _epoch):
        """检查点打包：连接器 + 顶部 LLM 层（原名，剥 .base）+ LoRA 适配器。"""
        _ck = {"connector": connector.state_dict(), "step": _step,
               "args": vars(args), "cursor": _pos, "epoch": _epoch,
               "manifest": str(args.manifest), "n_rows": len(rows)}
        top = args.save_llm_top or args.unfreeze_llm
        if top > 0:
            _nl = len(model.model.layers)
            _ck["llm"] = {n.replace(".base.", "."): t.detach().cpu().clone()
                          for n, t in model.model.layers.named_parameters()
                          if int(n.split(".")[0]) >= _nl - top and ".lora_" not in n}
        if lora_params:
            from src.lora import lora_state_dict
            alpha = args.lora_alpha if args.lora_alpha is not None else 2.0 * args.lora_rank
            _ck["lora"] = lora_state_dict(model)
            _ck["lora_cfg"] = {"rank": args.lora_rank, "alpha": alpha,
                               "dropout": args.lora_dropout,
                               "targets": args.lora_targets, "layers": args.lora_layers}
        return _ck

    log_path = out / "train_log.jsonl"
    step, t0, losses = resume["step"], time.time(), []
    for _ in range(step):  # 学习率日程快进到已训步数（LambdaLR 由步数决定）
        sched.step()
    for epoch in range(resume["epoch"], args.epochs):
        order = list(range(len(rows)))
        random.seed(args.seed + epoch)
        random.shuffle(order)
        start_pos = resume["cursor"] if (epoch == resume["epoch"]
                                         and resume["cursor"] is not None) else 0
        if start_pos:
            print(f"[游标续训] epoch{epoch} 从 order[{start_pos}:] 继续", flush=True)
        for pos, idx in enumerate(order):
            if pos < start_pos:
                continue
            row = rows[idx]
            inputs, layout, proxy = build_sample(processor, tokenizer, row, base,
                                                 video_pad_id, args.window_s,
                                                 no_fast_flow=args.no_fast_flow,
                                                 event_symbols=args.event_symbols,
                                                 symbol_flip_p=args.symbol_flip_p,
                                                 sym_rng=sym_rng, timeline_fn=timeline_fn)
            state["proxy"] = proxy
            state["layout"] = layout
            mm = {k: inputs[k] for k in ("pixel_values_videos", "video_grid_thw",
                                         "video_second_per_grid", "input_features",
                                         "feature_attention_mask") if k in inputs}
            try:
                out_fwd = model(input_ids=inputs["input_ids"].to("mps"),
                                attention_mask=inputs["attention_mask"].to("mps"),
                                labels=inputs["labels"].to("mps"),
                                **{k: v.to("mps") for k, v in mm.items()})
                if torch.isfinite(out_fwd.loss):
                    total_loss = out_fwd.loss
                    if (args.aux_head and connector.last_logits is not None
                            and row.get("task") != "general"):
                        type_idx = torch.tensor([TYPES.index(row["transition"]["type"])],
                                                device="mps")
                        aux = torch.nn.functional.cross_entropy(
                            connector.last_logits.unsqueeze(0), type_idx)
                        total_loss = out_fwd.loss + args.aux_weight * aux
                    total_loss.backward()
            except Exception as e:  # 前向/反向的 MPS int32 溢出等，逐样本隔离
                print(f"[跳过] step {step} {row['file']}: {type(e).__name__}: {str(e)[:70]}",
                      flush=True)
                opt.zero_grad(set_to_none=True)
                state["layout"] = None
                torch.mps.empty_cache()
                losses.append(losses[-1] if losses else 1.0)
                step += 1
                continue
            if not torch.isfinite(out_fwd.loss):
                print(f"[警告] step {step} loss 非有限值，跳过；lr 减半", flush=True)
                for g in opt.param_groups:
                    g["lr"] *= 0.5
                opt.zero_grad(set_to_none=True)
                losses.append(losses[-1] if losses else 1.0)
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.mps.empty_cache()
            losses.append(float(out_fwd.loss))
            step += 1
            if step % 10 == 0:
                mem = torch.mps.current_allocated_memory() / 1024**3
                print(f"[{step}/{total_steps}] epoch{epoch} loss(10均值)="
                      f"{sum(losses[-10:])/10:.4f} 显存={mem:.1f}GB "
                      f"速度={step/(time.time()-t0):.2f}步/秒", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": step, "loss10": sum(losses[-10:])/10}) + "\n")
            if step % 200 == 0:  # 周期保存（断电/中断后可作热启动）
                torch.save(pack_ckpt(step, pos, epoch), out / "ckpt_latest.pt")
            if (args.save_every and step % args.save_every == 0
                    and step < total_steps):  # 学习曲线快照（终态用 ckpt_final）
                torch.save(pack_ckpt(step, pos, epoch),
                           out / f"ckpt_step{step}.pt")
            if args.smoke_steps and step >= args.smoke_steps:
                break
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    uninstall()
    ck = pack_ckpt(step, len(order) if not args.smoke_steps else pos, epoch)
    torch.save(ck, out / "ckpt_final.pt")
    print(f"\n完成 {step} 步，最终 loss(50均值)={sum(losses[-50:])/min(50,len(losses)):.4f}")
    print(f"检查点: {out/'ckpt_final.pt'}")


if __name__ == "__main__":
    main()
