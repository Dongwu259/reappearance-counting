#!/usr/bin/env python3
"""研究 e 延伸：微调编码器后边界信号是否增强（配对探针）。

同一 18 条评测 clip、同一 0.5s 槽标签：
  - frozen：presence_head_real_v2_feats.npz 的 bands_ev（arm2 连接器，VideoMAE 冻结）
  - fine-tuned：用解冻训练后的连接器重新提取六带特征
两组各自做 GroupKFold（按 clip 分组）线性探针（edge vs 非 edge），比较 AUC / 召回。
训练与测试都在同一 18 clip 上做 CV——这是"特征内可读性"的上限比较，不是泛化估计。

用法：.venv/bin/python3 scripts/probe_boundary_ft.py --ckpt results/vm2_real145/ckpt_final.pt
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

from src.event_symbols import probe_fps, slot_labels  # noqa: E402
from train_presence_head_real import band_of_clip  # noqa: E402


def extract(ckpt, rows, out_npz):
    from src.fast_flow import FastFlowConnector
    ck = torch.load(ckpt, map_location="mps", weights_only=True)
    hidden = next(t.shape[0] for k, t in ck["connector"].items()
                  if k.endswith("projector.1.weight"))
    conn = FastFlowConnector(str(CD / "models/videomae-base"), hidden_size=hidden,
                             pool_mode=ck.get("args", {}).get("pool", "uniform"),
                             aux_head=ck.get("args", {}).get("aux_head", False),
                             diff_channel=ck.get("args", {}).get("diff_channel", False))
    conn.load_state_dict(ck["connector"])
    conn.to("mps").eval()
    bands, labels = [], []
    for i, r in enumerate(rows):
        clip = str(CD / "data" / r["file"])
        import av
        c = av.open(clip)
        nf = sum(1 for _ in c.decode(video=0))
        c.close()
        dur = nf / probe_fps(clip)
        V = max(1, min(50, round(dur * 2)))
        bands.append(band_of_clip(conn, clip, V))
        labels.append(np.array(slot_labels(r["episodes"], V, dur)))
        print(f"  [{i+1}/{len(rows)}] {Path(clip).name} V={V}", flush=True)
        torch.mps.empty_cache()
    np.savez(out_npz, bands=np.array(bands, dtype=object),
             labels=np.array(labels, dtype=object))
    print("→", out_npz)


def probe(bands, labels, tag):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    X = np.concatenate(bands).astype(np.float32)
    y = np.concatenate(labels).astype(int)
    g = np.concatenate([np.full(len(b), i) for i, b in enumerate(bands)])
    yb = (y == 2).astype(int)
    probs = np.zeros(len(yb))
    for tr, te in GroupKFold(n_splits=5).split(X, yb, g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0)
        clf.fit(sc.transform(X[tr]), yb[tr])
        probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (yb == 1)).sum())
    fp = int(((pred == 1) & (yb == 0)).sum())
    fn = int(((pred == 0) & (yb == 1)).sum())
    out = {"variant": tag, "auc": round(float(roc_auc_score(yb, probs)), 3),
           "recall": round(tp / max(1, tp + fn), 3),
           "precision": round(tp / max(1, tp + fp), 3),
           "base_rate": round(float(yb.mean()), 3), "n_slots": int(len(yb))}
    print(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/vm2_real145/ckpt_final.pt")
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--out", default="results/eval_realcount/probes/boundary_probe_ft.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(CD / args.manifest)]
    ft_npz = CD / "results/eval_realcount/probes/bands_ev_ft.npz"
    if not ft_npz.exists():
        extract(CD / args.ckpt, rows, ft_npz)
    zf = np.load(CD / "results/presence_head_real_v2_feats.npz", allow_pickle=True)
    frozen = probe(list(zf["bands_ev"]), list(zf["y_ev"]), "frozen")
    zt = np.load(ft_npz, allow_pickle=True)
    tuned = probe(list(zt["bands"]), list(zt["labels"]), "fine-tuned")
    Path(args.out).write_text(json.dumps({"frozen": frozen, "fine_tuned": tuned},
                                         ensure_ascii=False, indent=2))
    print("→", args.out)


if __name__ == "__main__":
    main()
