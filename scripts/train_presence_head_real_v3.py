#!/usr/bin/env python3
"""presence 头 v3：在 v2 缓存特征上加时间差分 / 更长上下文。

动机（P0-4）：部署头时间线把 REALCOUNT 封在 72.2%，而 oracle 100%；头的主要错误是
absent 召回 25%、edge 召回 25%、计数代理严重过分割。v2 特征是逐槽六带空间池化，
没有显式时间变化；物体出现/消失的瞬时变化应是最直接的缺席/边沿线索。

本脚本只读 results/presence_head_real_v2_feats.npz（零特征重提），训练 MLP 候选：
  ctx1       : [b(t-1), b(t), b(t+1)]                    （v2 复刻）
  ctx2       : [b(t-2)..b(t+2)]
  d1         : ctx1 + [b(t)-b(t-1), b(t+1)-b(t)]
  ad1        : ctx1 + [|b(t)-b(t-1)|, |b(t+1)-b(t)|]
类别权重 absent ∈ {4,8,16}；每配置 3 seed。按 slot/absent/edge/计数代理全量报告，
检查点逐个保存，供端到端 reader 评测挑选。

用法：.venv/bin/python3 scripts/train_presence_head_real_v3.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

CACHE = CD / "results/presence_head_real_v2_feats.npz"
OUTDIR = CD / "results/presence_heads_v3"
SWEEP = CD / "results/eval_realcount/probes/head_real_v3_sweep.json"

MODES = ("ctx1", "ctx2", "d1", "ad1")
ABS_W = (4.0, 8.0, 16.0)


def make_feats(b, mode):
    n = len(b)
    ix = lambda t: max(0, min(n - 1, t))
    rows = []
    for t in range(n):
        if mode == "ctx1":
            parts = [b[ix(t - 1)], b[ix(t)], b[ix(t + 1)]]
        elif mode == "ctx2":
            parts = [b[ix(t + c)] for c in range(-2, 3)]
        elif mode == "d1":
            parts = [b[ix(t - 1)], b[ix(t)], b[ix(t + 1)],
                     b[ix(t)] - b[ix(t - 1)], b[ix(t + 1)] - b[ix(t)]]
        elif mode == "ad1":
            parts = [b[ix(t - 1)], b[ix(t)], b[ix(t + 1)],
                     np.abs(b[ix(t)] - b[ix(t - 1)]),
                     np.abs(b[ix(t + 1)] - b[ix(t)])]
        else:
            raise ValueError(mode)
        rows.append(np.concatenate(parts))
    return np.stack(rows).astype(np.float32)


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


def eval_head(head, bands_ev, y_ev, dev, mode):
    hit = tot = 0
    per = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    c1 = c2 = c3 = 0
    for b, labs in zip(bands_ev, y_ev):
        f = make_feats(b, mode)
        with torch.no_grad():
            pred = head(torch.tensor(f, dtype=torch.float32, device=dev)).argmax(-1).cpu().numpy()
        hit += int((pred == labs).sum())
        tot += len(labs)
        for c in (0, 1, 2):
            per[c][1] += int((labs == c).sum())
            per[c][0] += int(((pred == c) & (labs == c)).sum())
        k = len(_runs(list(labs != 0), True))
        c1 += int(count_runs(pred, 1) == k)
        c2 += int(count_runs(pred, 2) == k)
        # 边沿簇 + 1 代理（读者学习"一串 | 是一个事件"）
        e = [1 if v == 2 else 0 for v in pred]
        c3 += int(len(_runs(e, 1)) + 1 == k)
    rec = {c: per[c][0] / max(1, per[c][1]) for c in (0, 1, 2)}
    return {"slot_acc": round(hit / max(1, tot), 4),
            "absent": round(rec[0], 3), "present": round(rec[1], 3),
            "edge": round(rec[2], 3), "count_run1": c1, "count_run2": c2,
            "count_edge1": c3, "n_clips": len(bands_ev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--sweep", default=str(SWEEP))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--abs-w", default=",".join(str(x) for x in ABS_W))
    args = ap.parse_args()
    modes = tuple(args.modes.split(","))
    abs_ws = tuple(float(x) for x in args.abs_w.split(","))
    outdir = Path(args.outdir)
    sweep_path = Path(args.sweep)
    z = np.load(args.cache, allow_pickle=True)
    bands_tr, y_tr = list(z["bands_tr"]), list(z["y_tr"])
    bands_ev, y_ev = list(z["bands_ev"]), list(z["y_ev"])
    print(f"缓存 {args.cache}：训练窗 {len(bands_tr)}，评测 clip {len(bands_ev)}")
    dev = "mps"
    outdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in modes:
        X = np.concatenate([make_feats(b, mode) for b in bands_tr])
        y = np.concatenate(y_tr).astype(np.int64)
        print(f"\n{mode}: X={X.shape} 分布={np.bincount(y, minlength=3)}")
        Xt = torch.tensor(X, dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.long, device=dev)
        for aw in abs_ws:
            w = torch.tensor([aw, 0.6, 2.0], device=dev)
            runs = []
            last = None
            for seed in (0, 1, 2):
                torch.manual_seed(seed)
                head = torch.nn.Sequential(
                    torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(),
                    torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)).to(dev)
                opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
                g = torch.Generator(device="cpu").manual_seed(seed)
                for _ in range(2000):
                    idx = torch.randint(0, len(yt), (1024,), generator=g).to(dev)
                    loss = torch.nn.functional.cross_entropy(head(Xt[idx]), yt[idx], weight=w)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                m = eval_head(head, bands_ev, y_ev, dev, mode)
                runs.append(m)
                last = head
            agg = {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in runs[0]}
            agg["std_slot"] = round(float(np.std([r["slot_acc"] for r in runs])), 4)
            key = f"{mode}_abs{int(aw)}"
            results[key] = agg
            tag = f"v3_{key}"
            torch.save({"head": last.state_dict(), "variant": tag,
                        "in_dim": X.shape[1], "ctx": 1 if mode in ("ctx1", "d1", "ad1") else 2,
                        "delta": mode in ("d1", "ad1"), "bands": True,
                        "slot_cap": 50, "classes": ["absent", "present", "edge"],
                        "slot_acc": agg["slot_acc"], "absent": agg["absent"],
                        "edge": agg["edge"], "mode": mode, "abs_w": aw},
                       outdir / f"{tag}.pt")
            print(f"  {key:14s} slot={agg['slot_acc']:.1%}±{agg['std_slot']:.1%} "
                  f"absent={agg['absent']:.0%} edge={agg['edge']:.0%} | "
                  f"run1 {agg['count_run1']:.1f} run2 {agg['count_run2']:.1f} "
                  f"edge1 {agg['count_edge1']:.1f} /18")
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n扫描结果 → {sweep_path}")


if __name__ == "__main__":
    main()
