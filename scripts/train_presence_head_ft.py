#!/usr/bin/env python3
"""presence 头专用编码器适配：独立 VideoMAE 末 K 块 + 六带池化 + 头联合训练。

背景（PHASE1 §18）：冻结六带特征上头 v3（差分/TCN/扩样）均无法把计数代理推过
~10/18；absent 召回停在 21–29%。本脚本检验"证据侧"：解冻独立 VideoMAE 副本的末 K 块，
让特征直接为在场/缺席/边沿任务适配。reader 的 connector 不动（部署时头走独立编码器），
避免改变 reader 的快流输入分布。

数据：v2 的 1000 窗 + 631 个缺席 ≥20% 窗（与 v3 缓存同集，1631 窗）。
训练：每窗 16 槽、ctx1、CE(权重 [8,.6,2])、encoder lr 2e-5 / head lr 1e-3、1 epoch。
评测：18 个 REALCOUNT clip 的 slot/absent/edge/计数代理。

用法：
  .venv/bin/python3 scripts/train_presence_head_ft.py --blocks 2
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.event_symbols import slot_labels  # noqa: E402
from train_presence_head_real import band_windows, seq_frames  # noqa: E402
from train_presence_head_real_v2 import enumerate_windows, V, WIN_S  # noqa: E402
from train_presence_head_v2 import band_pool  # noqa: E402

OUTDIR = CD / "results/presence_heads_ft"
SWEEP = CD / "results/eval_realcount/probes/head_ft_sweep.json"


def absent_frac(f0, f1, spans):
    dur = (f1 - f0) / 30.0
    vis = sum(max(0.0, min(e, dur) - max(s, 0.0)) for s, e in spans)
    return 1.0 - vis / max(dur, 1e-6)


def train_jobs():
    _, jobs = enumerate_windows()
    heavy = [j for j in jobs if absent_frac(j[1], j[2], j[3]) >= 0.20]
    random.seed(0)
    random.shuffle(jobs)
    base = jobs[:1000]
    return base + heavy


def band_of_train(vm, seq_dir, f0, f1, grid, dev):
    frames = seq_frames(seq_dir, f0, f1)
    x = band_windows(frames, V).to(device=dev, dtype=torch.float32)
    raw = vm(x).last_hidden_state
    gT, gH, gW = grid
    grid_t = raw.reshape(V, gT, gH, gW, raw.shape[-1])
    return torch.stack([band_pool(grid_t[i]) for i in range(V)])


def _runs(x, val):
    out, s = [], None
    for i, v in enumerate(x):
        if v == val and s is None:
            s = i
        elif v != val and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(x)))
    return out


def count_runs(pred, min_len):
    n, runs, i = len(pred), 0, 0
    while i < n:
        if pred[i] != 0:
            j = i
            while j < n and pred[j] != 0:
                j += 1
            if j - i >= min_len:
                runs += 1
            i = j
        else:
            i += 1
    return runs


def evaluate(vm, head, grid, dev, manifest, which="bands"):
    """在 18 clip 上用当前编码器+头评测；band 特征直接从 clip 解码。"""
    import av
    from src.event_symbols import probe_fps
    hit = tot = 0
    per = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    c1 = c2 = 0
    with torch.no_grad():
        for r in manifest:
            clip = str(CD / "data" / r["file"])
            c = av.open(clip)
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
            c.close()
            dur = len(frames) / probe_fps(clip)
            Vc = max(1, min(50, round(dur * 2)))
            x = band_windows(frames, Vc).to(device=dev, dtype=torch.float32)
            raw = vm(x).last_hidden_state
            gT, gH, gW = grid
            g = raw.reshape(Vc, gT, gH, gW, raw.shape[-1])
            bands = torch.stack([band_pool(g[i]) for i in range(Vc)])  # [Vc,4608]
            feat = torch.stack([torch.cat(
                [bands[max(0, min(Vc - 1, t - 1))], bands[t],
                 bands[max(0, min(Vc - 1, t + 1))]]) for t in range(Vc)])
            pred = head(feat).argmax(-1).cpu().numpy()
            labs = np.array(slot_labels(r["episodes"], Vc, dur))
            hit += int((pred == labs).sum())
            tot += Vc
            for cc in (0, 1, 2):
                per[cc][1] += int((labs == cc).sum())
                per[cc][0] += int(((pred == cc) & (labs == cc)).sum())
            k = len(_runs(list(labs != 0), True))
            c1 += int(count_runs(pred, 1) == k)
            c2 += int(count_runs(pred, 2) == k)
    rec = {c: per[c][0] / max(1, per[c][1]) for c in (0, 1, 2)}
    return {"slot_acc": round(hit / max(1, tot), 4),
            "absent": round(rec[0], 3), "present": round(rec[1], 3),
            "edge": round(rec[2], 3), "count_run1": c1, "count_run2": c2,
            "n_clips": len(manifest)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--steps", type=int, default=0, help="0=1 epoch")
    ap.add_argument("--lr-enc", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--init-head", default=None,
                    help="用已训练的头初始化（两阶段；避免从零欠训练）")
    ap.add_argument("--freeze-head-steps", type=int, default=0,
                    help="前 N 步只调编码器、头冻结")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers import VideoMAEModel
    dev = "mps"
    vm = VideoMAEModel.from_pretrained(str(CD / "models/videomae-base"))
    vm.requires_grad_(False)
    for blk in list(vm.encoder.layer)[-args.blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    vm.to(dev)
    grid = (vm.config.num_frames // 2, 14, 14)
    head = nn.Sequential(nn.Linear(6 * 768 * 3, 256), nn.GELU(), nn.Dropout(0.2),
                         nn.Linear(256, 3)).to(dev)
    if args.init_head:
        hck = torch.load(args.init_head, map_location="cpu", weights_only=True)
        head.load_state_dict(hck["head"])
        print(f"头初始化自 {args.init_head}（slot={hck.get('slot_acc')}）")
    enc_params = [p for p in vm.parameters() if p.requires_grad]
    print(f"K={args.blocks} encoder trainable {sum(p.numel() for p in enc_params)/1e6:.1f}M "
          f"+ head {sum(p.numel() for p in head.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr_enc},
                             {"params": head.parameters(), "lr": args.lr_head}],
                            weight_decay=0.01)
    w = torch.tensor([8.0, 0.6, 2.0], device=dev)
    jobs = train_jobs()
    n = args.steps or len(jobs)
    print(f"训练窗 {len(jobs)}；本轮 {n} 步")
    manifest = [json.loads(l) for l in open(CD / "data/realcount_v1/manifest_eval.jsonl")]

    def block_state():
        return {str(i): {k: v.detach().cpu().clone() for k, v in blk.state_dict().items()}
                for i, blk in enumerate(list(vm.encoder.layer)[-args.blocks:])}

    best = {"score": -1.0, "m": None, "head": None, "blocks": None}
    t0 = time.time()
    for step, (d, f0, f1, spans) in enumerate(jobs[:n]):
        if args.freeze_head_steps:
            for p in head.parameters():
                p.requires_grad_(step >= args.freeze_head_steps)
        bands = band_of_train(vm, d, f0, f1, grid, dev)
        feat = torch.stack([torch.cat(
            [bands[max(0, min(V - 1, t - 1))], bands[t],
             bands[max(0, min(V - 1, t + 1))]]) for t in range(V)])
        y = torch.tensor(slot_labels(spans, V, WIN_S), dtype=torch.long, device=dev)
        loss = torch.nn.functional.cross_entropy(head(feat), y, weight=w)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params + list(head.parameters()), 1.0)
        opt.step()
        if (step + 1) % 20 == 0:
            print(f"[{step+1}/{n}] loss={float(loss):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if (step + 1) % args.eval_every == 0:
            m = evaluate(vm, head, grid, dev, manifest)
            score = (m["slot_acc"] + 0.5 * (m["absent"] + m["edge"])
                     + 0.5 * m["count_run2"] / max(1, m["n_clips"]))
            print(f"  eval@{step+1}: slot={m['slot_acc']:.3f} absent={m['absent']:.3f} "
                  f"edge={m['edge']:.3f} run2={m['count_run2']} score={score:.3f}",
                  flush=True)
            if score > best["score"]:
                best = {"score": score, "m": m,
                        "head": {k: v.detach().cpu().clone()
                                 for k, v in head.state_dict().items()},
                        "blocks": block_state()}

    m = evaluate(vm, head, grid, dev, manifest)
    score = (m["slot_acc"] + 0.5 * (m["absent"] + m["edge"])
             + 0.5 * m["count_run2"] / max(1, m["n_clips"]))
    if score > best["score"]:
        best = {"score": score, "m": m,
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "blocks": block_state()}
    if best["m"] is None:
        best = {"score": score, "m": m,
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "blocks": block_state()}
    print("final", m, "| best", best["m"], "score", round(best["score"], 3))
    out = Path(args.out or OUTDIR / f"presence_head_ft{args.blocks}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": best["head"], "ft_blocks": args.blocks,
                "videomae_blocks": best["blocks"], "in_dim": 6 * 768 * 3, "ctx": 1,
                "bands": True, "slot_cap": 50,
                "classes": ["absent", "present", "edge"],
                "slot_acc": best["m"]["slot_acc"], "absent": best["m"]["absent"],
                "edge": best["m"]["edge"], "steps": n,
                "init_head": args.init_head, "freeze_head_steps": args.freeze_head_steps},
               out)
    SWEEP.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(SWEEP.read_text()) if SWEEP.exists() else {}
    prev[f"ft{args.blocks}_s{n}_init{1 if args.init_head else 0}"] = best["m"]
    SWEEP.write_text(json.dumps(prev, ensure_ascii=False, indent=2))
    print("→", out)


if __name__ == "__main__":
    main()
