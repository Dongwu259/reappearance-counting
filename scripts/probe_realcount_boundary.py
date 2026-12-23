#!/usr/bin/env python3
"""研究 d：冻结特征的 0.5s 槽「边界」线性探针（2026-10-18）。

问题：episode 边界（进入/离开）在冻结的 VideoMAE 六带特征里是否**线性可读**？
  - 特征：presence_head_real_v2_feats.npz（1000 训练窗 × 16 槽 × 4608；18 评测 clip）
  - 标签：slot_labels 三类（0 缺席 / 1 在场 / 2 边界）
  - 读出：逻辑回归（linear）vs 同特征 MLP 头（§8.4，引用其结果）
  - 对照：置换标签重训（确认非过拟合噪声）、多数类基线
特征已缓存，本探针秒级~分钟级，不再前向模型。

用法：.venv/bin/python3 scripts/probe_realcount_boundary.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CD = Path(__file__).resolve().parents[1]
FEATS = CD / "results/presence_head_real_v2_feats.npz"
OUT = CD / "results/eval_realcount/probes/boundary_probe.json"
MLP_REF = CD / "results/eval_realcount/probes/head_real_v2_sweep.json"


def ctx_stack(arrs, ctx=0):
    if not ctx:
        return arrs
    out = []
    for f in arrs:
        n = len(f)
        out.append(np.stack([np.concatenate(
            [f[max(0, min(n - 1, t + c))] for c in (-ctx, 0, ctx)]) for t in range(n)]))
    return out


def main():
    z = np.load(FEATS, allow_pickle=True)
    b_tr, y_tr = list(z["bands_tr"]), list(z["y_tr"])
    b_ev, y_ev = list(z["bands_ev"]), list(z["y_ev"])

    results = {}
    for ctx in (0, 1):
        Xtr = np.concatenate(ctx_stack(b_tr, ctx)).astype(np.float32)
        ytr = np.concatenate([np.asarray(y) for y in y_tr]).astype(int)
        Xev = np.concatenate(ctx_stack(b_ev, ctx)).astype(np.float32)
        yev = np.concatenate([np.asarray(y) for y in y_ev]).astype(int)

        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xev_s = sc.transform(Xtr), sc.transform(Xev)

        # ---- 二分类：边界 vs 非边界 ----
        ytr_b = (ytr == 2).astype(int)
        yev_b = (yev == 2).astype(int)
        clf = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0, n_jobs=-1)
        clf.fit(Xtr_s, ytr_b)
        prob = clf.predict_proba(Xev_s)[:, 1]
        pred = (prob >= 0.5).astype(int)
        tp = int(((pred == 1) & (yev_b == 1)).sum())
        fp = int(((pred == 1) & (yev_b == 0)).sum())
        fn = int(((pred == 0) & (yev_b == 1)).sum())
        results[f"edge_binary_ctx{ctx}"] = {
            "auc": round(float(roc_auc_score(yev_b, prob)), 3),
            "recall": round(tp / max(1, tp + fn), 3),
            "precision": round(tp / max(1, tp + fp), 3),
            "base_rate": round(float(yev_b.mean()), 3),
        }
        # 置换对照：打乱训练标签，重训
        rng = np.random.RandomState(0)
        yperm = ytr_b.copy()
        rng.shuffle(yperm)
        clf_p = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0, n_jobs=-1)
        clf_p.fit(Xtr_s, yperm)
        results[f"edge_binary_perm_ctx{ctx}"] = {
            "auc": round(float(roc_auc_score(yev_b, clf_p.predict_proba(Xev_s)[:, 1])), 3)}

        # ---- 三分类（缺席/在场/边界）----
        clf3 = LogisticRegression(max_iter=800, class_weight="balanced", C=1.0, n_jobs=-1)
        clf3.fit(Xtr_s, ytr)
        p3 = clf3.predict(Xev_s)
        rec = {}
        for c, name in ((0, "absent"), (1, "present"), (2, "edge")):
            m = yev == c
            rec[name] = round(float((p3[m] == c).mean()), 3) if m.any() else None
        results[f"three_class_ctx{ctx}"] = {
            "acc": round(float((p3 == yev).mean()), 3),
            "recall": rec,
            "majority": round(float(np.bincount(yev, minlength=3).max() / len(yev)), 3),
        }
        print(f"ctx={ctx} 二分类边界 AUC={results[f'edge_binary_ctx{ctx}']['auc']} "
              f"recall={results[f'edge_binary_ctx{ctx}']['recall']} "
              f"| 置换 AUC={results[f'edge_binary_perm_ctx{ctx}']['auc']} "
              f"| 三分类 acc={results[f'three_class_ctx{ctx}']['acc']} {rec}", flush=True)

    if MLP_REF.exists():
        sw = json.load(open(MLP_REF))
        best = sw.get("best")
        if best and best in sw.get("sweep", {}):
            results["mlp_head_ref"] = {"variant": best, **sw["sweep"][best]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("→", OUT)


if __name__ == "__main__":
    main()
