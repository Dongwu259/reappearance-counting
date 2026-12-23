#!/usr/bin/env python3
"""presence 头 v3-TCN：用小型时序卷积建模槽序列，替代逐槽 MLP。

动机：v2/v3 MLP 的 slot 指标尚可，但输出游程结构差（计数代理 7–10/18），因为逐槽
分类没有连续性约束。TCN 的感受野覆盖多个槽，可学习“一段在场/一次边界”的游程结构。
特征沿用缓存六带（4608 维/槽），先做逐维标准化；全卷积结构可处理任意长度（评测 clip
最长 50 槽）。

用法：.venv/bin/python3 scripts/train_presence_head_real_v3tcn.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
CACHE = CD / "results/presence_head_real_v2_feats.npz"
OUT = CD / "results/presence_heads_v3/v3_tcn_abs8.pt"
SWEEP = CD / "results/eval_realcount/probes/head_real_v3tcn_sweep.json"


class TCN(nn.Module):
    def __init__(self, in_dim=4608, ch=256, nclass=3):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, ch, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.GELU(),
                          nn.Dropout(0.1),
                          nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.GELU())
            for d in (1, 2, 4)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, ch) for _ in range(3)])
        self.out = nn.Conv1d(ch, nclass, 1)

    def forward(self, x):  # [B,V,D] -> [B,V,3]
        h = self.inp(x.transpose(1, 2))
        for blk, norm in zip(self.blocks, self.norms):
            h = norm(h + blk(h))
        return self.out(h).transpose(1, 2)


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


def eval_head(head, B, Y, mean, std, dev):
    hit = tot = 0
    per = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    c1 = c2 = c3 = 0
    for b, labs in zip(B, Y):
        b = np.asarray(b, dtype=np.float32)
        x = torch.tensor((b - mean) / std, dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            pred = head(x).argmax(-1)[0].cpu().numpy()
        hit += int((pred == labs).sum())
        tot += len(labs)
        for c in (0, 1, 2):
            per[c][1] += int((labs == c).sum())
            per[c][0] += int(((pred == c) & (labs == c)).sum())
        k = len(_runs(list(labs != 0), True))
        c1 += int(count_runs(pred, 1) == k)
        c2 += int(count_runs(pred, 2) == k)
        c3 += int(len(_runs([1 if v == 2 else 0 for v in pred], 1)) + 1 == k)
    rec = {c: per[c][0] / max(1, per[c][1]) for c in (0, 1, 2)}
    return {"slot_acc": round(hit / max(1, tot), 4), "absent": round(rec[0], 3),
            "present": round(rec[1], 3), "edge": round(rec[2], 3),
            "count_run1": c1, "count_run2": c2, "count_edge1": c3,
            "n_clips": len(B)}


def main():
    z = np.load(CACHE, allow_pickle=True)
    Btr, Ytr = list(z["bands_tr"]), list(z["y_tr"])
    Bev, Yev = list(z["bands_ev"]), list(z["y_ev"])
    allb = np.concatenate(Btr).astype(np.float32)
    mean = allb.mean(0)
    std = allb.std(0) + 1e-6
    print("训练槽", allb.shape, "mean/std 范围",
          round(float(mean.mean()), 3), round(float(std.mean()), 3))
    X = torch.tensor((allb - mean) / std, dtype=torch.float32)
    y = torch.tensor(np.concatenate(Ytr).astype(np.int64))
    # 按窗口切分，保持时序
    Xw = [torch.tensor((np.asarray(b, dtype=np.float32) - mean) / std,
                       dtype=torch.float32) for b in Btr]
    yw = [torch.tensor(yy.astype(np.int64)) for yy in Ytr]
    dev = "mps"
    w = torch.tensor([8.0, 0.6, 2.0], device=dev)
    runs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        head = TCN().to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        g = torch.Generator().manual_seed(seed)
        for step in range(2000):
            idx = torch.randint(0, len(Xw), (32,), generator=g)
            xb = torch.stack([Xw[i] for i in idx]).to(dev)
            yb = torch.stack([yw[i] for i in idx]).to(dev)
            loss = torch.nn.functional.cross_entropy(head(xb).reshape(-1, 3),
                                                     yb.reshape(-1), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = eval_head(head, Bev, Yev, mean, std, dev)
        runs.append(m)
        print(f"seed{seed} slot={m['slot_acc']:.3f} absent={m['absent']:.3f} "
              f"edge={m['edge']:.3f} run1={m['count_run1']} run2={m['count_run2']} "
              f"edge1={m['count_edge1']}", flush=True)
    agg = {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in runs[0]}
    agg["std_slot"] = round(float(np.std([r["slot_acc"] for r in runs])), 4)
    print("mean", agg)
    # 用最后一个 seed 的权重保存（3 seed 指标接近；如需集成可另存多个）
    torch.save({"head": head.state_dict(), "variant": "tcn(real-v3,abs8)",
                "arch": "tcn", "in_dim": 4608, "ch": 256,
                "mean": mean.tolist(), "std": std.tolist(),
                "bands": True, "ctx": 0, "delta": False, "slot_cap": 50,
                "classes": ["absent", "present", "edge"],
                "slot_acc": agg["slot_acc"], "absent": agg["absent"],
                "edge": agg["edge"]}, OUT)
    SWEEP.write_text(json.dumps({"runs": runs, "mean": agg}, ensure_ascii=False, indent=2))
    print("→", OUT)


if __name__ == "__main__":
    main()
