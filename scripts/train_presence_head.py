#!/usr/bin/env python3
"""A-arm1 第一步：presence/edge 头（连接器 1s 窗特征 → 3 类槽标签）。

设计（A_diag + B 系列结论合成）：
  - A 诊断：episode 结构在虚拟行 token 里局部可探（2s 窗在场 CV 93%）、全局
    不可聚合 → 把它显式化为离散符号（count_obj 100% = 离散可数即满分的
    存在性证明）。
  - 头输入 = run11 连接器 forward_windows（1s 窗 × 196 token 均值，冻结）；
    标签从 v4 episodes 构造即知：每 1s 槽 ∈ {absent, present, edge}
    （edge = 槽内含 episode 边界；nogap 连续在场时 edge=回绕事件）。
  - 产出：head.pt + 槽级精度 + 时间线级计数精度（gap=present-run 数，
    nogap=edge 数）——≥95% 槽精度才进 arm1 SFT（符号噪声可控）。

用法：.venv/bin/python3 scripts/train_presence_head.py [--limit N]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.fast_flow import FastFlowConnector  # noqa: E402

CLASSES = {0: "absent", 1: "present", 2: "edge"}


def slot_labels(episodes, V, dur):
    """每 1s 槽标签（槽 s 覆盖 [s*dur/V, (s+1)*dur/V)）。"""
    boundaries = sorted({round(b, 3) for ep in episodes for b in ep})
    labels = []
    for s in range(V):
        lo, hi = s * dur / V, (s + 1) * dur / V
        if any(lo < b <= hi for b in boundaries):
            labels.append(2)
        elif any(not (ep[1] <= lo or ep[0] >= hi) for ep in episodes):
            labels.append(1)
        else:
            labels.append(0)
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/unfz_run11/ckpt_final.pt")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--feat-cache", default="results/presence_head_feats.npz")
    ap.add_argument("--out", default="results/presence_head.pt")
    args = ap.parse_args()

    cache = Path(args.feat_cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        feats, labels = list(z["feats"]), list(z["labels"])
        print(f"特征缓存命中 {len(feats)} 片段")
    else:
        ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
        ck_args = ck.get("args", {})
        hidden = next(t.shape[0] for k, t in ck["connector"].items()
                      if k.endswith("projector.1.weight"))
        conn = FastFlowConnector(args.videomae, hidden_size=hidden,
                                 pool_mode=ck_args.get("pool", "uniform"),
                                 aux_head=ck_args.get("aux_head", False),
                                 diff_channel=ck_args.get("diff_channel", False))
        conn.load_state_dict(ck["connector"])
        conn.to("mps").eval()

        rows = [json.loads(l) for l in open(CD / "data/count_v4/manifest.jsonl")]
        eval_files = {json.loads(l)["file"] for l in
                      open(CD / "data/count_v4/manifest_eval.jsonl")}
        rows += [json.loads(l) for l in open(CD / "data/count_v4/manifest_eval.jsonl")]
        if args.limit:  # 冒烟：训练/留验各取一半，保证两侧非空
            rows = rows[:args.limit // 2] + rows[-args.limit // 2:]
        feats, labels = [], []
        import time
        t0 = time.time()
        for i, r in enumerate(rows):
            clip = str(CD / "data" / r["file"])
            try:
                import av
                c = av.open(clip)
                nf = sum(1 for _ in c.decode(video=0))
                c.close()
                dur = nf / 24.0
                V = max(1, min(16, round(dur * 2)))   # 0.5s 槽
                with torch.no_grad():
                    toks = conn.forward_windows(clip, V, 196, "mps", torch.bfloat16)
                slot_feat = toks.float().cpu().numpy().reshape(V, 196, -1).mean(axis=1)
                feats.append(slot_feat)
                labels.append({"file": r["file"], "kind": r["kind"], "k": r["k"],
                               "V": V, "slots": slot_labels(r["episodes"], V, dur),
                               "is_eval": r["file"] in eval_files})
                if (i + 1) % 60 == 0:
                    print(f"  [{i+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"  [跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
        np.savez(cache, feats=np.array(feats, dtype=object),
                 labels=np.array(labels, dtype=object))

    # ===== 头训练：MLP 3584→256→3，槽级 CE =====
    eval_mask = [L["is_eval"] for L in labels]
    X_tr = np.concatenate([f for f, e in zip(feats, eval_mask) if not e])
    y_tr = np.concatenate([np.array(L["slots"]) for L, e in zip(labels, eval_mask) if not e])
    X_te = np.concatenate([f for f, e in zip(feats, eval_mask) if e])
    y_te = np.concatenate([np.array(L["slots"]) for L, e in zip(labels, eval_mask) if e])
    print(f"槽样本：训练 {len(y_tr)}（{Counter(y_tr.tolist())}）/ 留验 {len(y_te)}（{Counter(y_te.tolist())}）")

    # 槽特征 → 邻域上下文拼接（f[t-1],f[t],f[t+1]）：边界=相邻槽对比，
    # edge 召回 40%→81%（类权 [1,0.6,2] 平衡 present 牺牲）
    def with_ctx(fs):
        out = []
        for f in fs:
            n = len(f)
            out.append(np.stack([np.concatenate(
                [f[max(0, min(n - 1, t + c))] for c in (-1, 0, 1)]) for t in range(n)]))
        return out

    feats_c = with_ctx(feats)
    X_tr = np.concatenate([f for f, e in zip(feats_c, eval_mask) if not e])
    X_te = np.concatenate([f for f, e in zip(feats_c, eval_mask) if e])
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    head = torch.nn.Sequential(
        torch.nn.Linear(X_tr.shape[1], 256), torch.nn.GELU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=dev)
    ytr_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    Xte_t = torch.tensor(X_te, dtype=torch.float32, device=dev)
    for step in range(400):
        idx = torch.randint(0, len(ytr_t), (1024,), device=dev)
        loss = torch.nn.functional.cross_entropy(head(Xtr_t[idx]), ytr_t[idx],
                                                  weight=torch.tensor([1.0, 0.6, 2.0],
                                                                      device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred_te = head(Xte_t).argmax(-1).cpu().numpy()
    acc = float((pred_te == y_te).mean())
    print(f"\n槽级精度（留验）: {acc:.1%}")
    for c in (0, 1, 2):
        m = y_te == c
        print(f"  {CLASSES[c]:8s} recall {float((pred_te[m]==c).mean()):.0%} (n={int(m.sum())})")

    # ===== 时间线级：头预测 → episode 计数 =====
    ok = {"count_gap": [0, 0], "count_nogap": [0, 0]}
    ptr = 0
    for f, L in zip(feats, labels):
        n = L["V"]
        if L["is_eval"]:
            p = pred_te[ptr:ptr + n]; ptr += n
            if L["kind"] == "count_gap":       # present-run 计数（0.5s 槽，min_run=2 抗单槽噪声）
                pres = (p != 0)
                runs = in_run = run_len = 0
                for b in list(pres) + [False]:
                    if b:
                        in_run = True; run_len += 1
                    else:
                        if in_run and run_len >= 2: runs += 1
                        in_run = False; run_len = 0
                cnt = runs
            else:                               # nogap：回绕事件 = 边界数-1（首边界恒为起步）
                cnt = max(1, int((p == 2).sum()) - 1)
            ok[L["kind"]][0] += (cnt == L["k"])
            ok[L["kind"]][1] += 1
    for k, (a, b) in ok.items():
        if b:
            print(f"时间线计数 {k}: {a}/{b} = {a/b:.0%}")

    torch.save({"head": head.state_dict(), "in_dim": X_tr.shape[1], "ctx": 1,
                "classes": list(CLASSES.values()), "slot_acc": acc}, args.out)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
