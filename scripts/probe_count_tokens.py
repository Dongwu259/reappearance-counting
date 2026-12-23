#!/usr/bin/env python3
"""A 诊断②：连接器 token 流的 episode 结构线性可探性（run11 检查点）。

问题（由诊断①引出）：同物计数失败是"token 流里没有 episode 结构"（表征侧）
还是"结构在但 LLM 聚合不出来"（聚合侧）？若 P1（窗口在场）/P2（次数 k）在
连接器 token 上线性可探而模型答不对 → 聚合侧；若不可探 → 表征侧，ID 嵌入
注入点（连接器）对症。

GT 链：纯红方块颜色检测（cv2）→ 逐帧在场 → 与 manifest k 交叉验证
（episode 数应=k，全部 315 条 gap 片段上报告一致率=检测器独立验证）。
探针特征 = run11 连接器 forward_windows 输出（= LLM 实际看到的虚拟行 token，
V×196×3584，与 unified_inject 布局同参：window 4s、tpr 196）。

用法：.venv/bin/python3 scripts/probe_count_tokens.py [--limit N]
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

def presence_from_clip(path: str):
    """逐帧红方块在场检测。返回 (n_frames, presence_bool, red_frac)。

    球是 ffmpeg color=c=red 纯红 (BGR 0,0,255)，掩码收紧到近饱和红；
    再要求最大连通域 ≥900px²（球 36-64px 实心方块 ≥1296px²；背景红色
    弥散为碎块——实测间隙期背景红 frac 可达 1% 与球同量级，分数阈值不可分）。
    """
    import av
    import cv2
    import numpy as np
    c = av.open(path)
    pres, fracs = [], []
    for fr in c.decode(video=0):
        img = fr.to_ndarray(format="bgr24")
        m = ((img[:, :, 2] >= 215) & (img[:, :, 1] <= 40) & (img[:, :, 0] <= 40)
             ).astype(np.uint8)
        # 形状判据：球 = 30-70px 实心方块。大面积背景红（~30k px² 纯红砖
        # 实测存在）与运动红边（XOR 判据实测被水面波光污染）都被排除。
        found = False
        if m.any():
            n_lab, lab_ids, stats, _ = cv2.connectedComponentsWithStats(m)
            for lab in range(1, n_lab):
                x, y, w, h, a = stats[lab]
                if 28 <= w <= 72 and 28 <= h <= 72 and a >= 800 and a / (w * h) >= 0.75:
                    found = True
                    break
        fracs.append(1.0 if found else 0.0)
        pres.append(found)
    c.close()
    return len(pres), np.array(pres), np.array(fracs)


def episodes(pres: np.ndarray, min_gap: int = 8, min_run: int = 15) -> int:
    """在场 run 数。真实穿越 ≥1.6s（38 帧）、间隙 ≥0.4s（10 帧）——
    丢弃 <min_run 帧的短 run（背景红色误检噪声），间隔 ≥min_gap 帧才分裂。"""
    runs = []
    start = None
    for i, p in enumerate(pres):
        if p and start is None:
            start = i
        elif not p and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(pres)))
    runs = [(a, b) for a, b in runs if b - a >= min_run]
    n = 0
    for j, (a, b) in enumerate(runs):
        if j == 0 or a - runs[j - 1][1] >= min_gap:
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/unfz_run11/ckpt_final.pt")
    ap.add_argument("--model", default="models/Qwen2.5-Omni-7B")
    ap.add_argument("--videomae", default="models/videomae-base")
    ap.add_argument("--limit", type=int, default=0, help="0=全部 gap 片段")
    ap.add_argument("--window-s", type=float, default=4.0,
                    help="虚拟行窗口长度（4s=与训练/评测一致；2s=粒度敏感性臂）")
    ap.add_argument("--feat-cache", default="results/probe_count_tokens_feats.npz")
    ap.add_argument("--out", default="results/probe_count_tokens")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = CD / "data"

    eval_files = {json.loads(l)["file"] for l in open(CD / "data/count_v3/manifest_eval.jsonl")}
    rows = [json.loads(l) for l in open(CD / "data/count_v3/manifest.jsonl")]
    # 留验文件不在 manifest.jsonl 里（工厂分写出库）——探针测试集需要它们
    rows += [json.loads(l) for l in open(CD / "data/count_v3/manifest_eval.jsonl")]
    rows = [r for r in rows if r["kind"] == "count_gap"]          # episode GT 良定义
    if args.limit:
        rows = rows[:args.limit]

    cache = Path(args.feat_cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        feats_all, labels_all = list(z["feats"]), list(z["labels"])
        print(f"特征缓存命中 {len(feats_all)} 片段")
    else:
        ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
        ck_args = ck.get("args", {})
        # hidden_size 从 checkpoint 投影层形状反推（避免整模型加载）
        hidden = next(t.shape[0] for k_, t in ck["connector"].items()
                      if k_.endswith("projector.1.weight"))  # Linear(d, hidden) → (hidden, d)
        conn = FastFlowConnector(args.videomae, hidden_size=hidden,
                                 pool_mode=ck_args.get("pool", "uniform"),
                                 aux_head=ck_args.get("aux_head", False),
                                 diff_channel=ck_args.get("diff_channel", False))
        conn.load_state_dict(ck["connector"])
        conn.to("mps").eval()

        feats_all, labels_all = [], []
        import time
        t0 = time.time()
        for i, r in enumerate(rows):
            clip = str(base / r["file"])
            try:
                nf, pres, fracs = presence_from_clip(clip)
                dur = nf / 24.0
                V = max(1, min(8, round(dur / args.window_s)))
                with torch.no_grad():
                    toks = conn.forward_windows(clip, V, 196, "mps", torch.bfloat16)
                toks = toks.float().cpu().numpy().reshape(V, 196, -1)
                # 窗口在场标签：与 forward_windows 相同的 linspace 分帧
                bounds = np.linspace(0, nf, V + 1).round().astype(int)
                wpres = [bool(pres[bounds[v]:bounds[v + 1]].any()) for v in range(V)]
                feats_all.append(toks.mean(axis=1))               # (V, hidden) 窗口均值
                labels_all.append({
                    "file": r["file"], "k": r["k"], "V": V,
                    "window_presence": wpres, "episodes": episodes(pres),
                    "presence_rate": float(pres.mean()), "is_eval": r["file"] in eval_files,
                })
                if (i + 1) % 40 == 0:
                    print(f"  [{i+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"  [跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
        np.savez(cache, feats=np.array(feats_all, dtype=object),
                 labels=np.array(labels_all, dtype=object))

    # ===== 检测器验证 + 探针 =====
    agree = sum(1 for L in labels_all if L["episodes"] == L["k"])
    print(f"\n颜色检测器独立验证：episodes==k {agree}/{len(labels_all)} "
          f"（{agree/max(1,len(labels_all)):.0%}）")
    dis = Counter((L["k"], L["episodes"]) for L in labels_all if L["episodes"] != L["k"])
    if dis:
        print(f"不一致 (k, detected): {dict(sorted(dis.items())[:8])}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedKFold

    def cv_acc(X, y, seed=0):
        """分层 5 折 CV 平均准确率（逐折拟合，报告均值）。"""
        accs = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            p = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            accs.append(p.score(X[te], y[te]))
        return float(np.mean(accs))

    # P1 窗口在场：全量窗口 5 折 CV（留验臂负类窗口太少会退化，改全量分层）
    Xw = np.concatenate([f for f in feats_all])
    yw = np.concatenate([np.array(L["window_presence"]) for L in labels_all]).astype(int)
    p1 = LogisticRegression(max_iter=2000).fit(Xw, yw)   # 全量拟合供 P2b 用
    absent_recall = float((p1.predict(Xw[yw == 0]) == 0).mean()) if (yw == 0).any() else None
    acc1 = cv_acc(Xw, yw)
    print(f"\nP1 窗口在场探针（{args.window_s:.0f}s 窗，n={len(yw)}，"
          f"在场率={yw.mean():.0%}，多数基线={max(yw.mean(), 1-yw.mean()):.0%}）"
          f"：5折CV acc={acc1:.1%}，缺席类训练集召回={absent_recall}")

    # P2 次数 k：全片 token 均值 → k∈{1,2,3}，5 折 CV
    Xk = np.stack([f.mean(0) for f in feats_all])
    yk = np.array([L["k"] for L in labels_all])
    acc2 = cv_acc(Xk, yk)
    p2 = LogisticRegression(max_iter=2000).fit(Xk, yk)
    maj = Counter(yk).most_common(1)[0]
    print(f"P2 次数 k 探针（n={len(yk)}，多数基线={maj[1]/len(yk):.0%}）：5折CV acc={acc2:.1%}")
    print(classification_report(yk, p2.predict(Xk), digits=2, zero_division=0))

    # P2b 在场序列 → episode 计数（线性探针 × 序列聚合，无 LLM）
    pred_eps = []
    for f in feats_all:
        wp = p1.predict(f)
        pred_eps.append(episodes(np.array([bool(x) for x in wp]), min_gap=1))
    acc2b = float(np.mean([p == L["k"] for p, L in zip(pred_eps, labels_all)]))
    print(f"P2b P1在场→episode 计数聚合（训练集口径）：acc={acc2b:.1%}")

    (out / "summary.json").write_text(json.dumps({
        "window_s": args.window_s,
        "n_clips": len(labels_all),
        "detector_agreement": agree / max(1, len(labels_all)),
        "P1_window_presence": {"cv_acc": acc1, "n": int(len(yw)),
                               "present_rate": float(yw.mean()),
                               "absent_recall_train": absent_recall},
        "P2_count_k": {"cv_acc": acc2, "n": int(len(yk)),
                       "baseline": maj[1] / len(yk)},
        "P2b_episodes_from_P1": {"acc": acc2b},
    }, ensure_ascii=False, indent=2))
    print(f"\n汇总 → {out}/summary.json")


if __name__ == "__main__":
    main()
