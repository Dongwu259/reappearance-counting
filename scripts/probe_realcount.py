#!/usr/bin/env python3
"""REALCOUNT 探针（阶段一 R-probe-P1/P2）：真实视频上"局部在场可读 / 全局计数≈时长代理"复测。

P1：连接器逐窗 token（LLM 实际消费的运动证据）→ 0.5s 槽在场二分类，5 折 CV（按 clip 分组）
    vs 多数类基线。
P2：池化 token → k 三分类 CV；对照 = 仅时长特征基线 + 置换对照（打乱 k）。

用法：.venv/bin/python3 scripts/probe_realcount.py --out results/eval_realcount/probes
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.event_symbols import n_slots, probe_fps, slot_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/unfz_run11/ckpt_final.pt")
    ap.add_argument("--manifest", default="data/realcount_v1/manifest_eval.jsonl")
    ap.add_argument("--out", default="results/eval_realcount/probes")
    ap.add_argument("--slot-cap", type=int, default=50)
    args = ap.parse_args()

    import torch
    from src.fast_flow import FastFlowConnector

    rows = [json.loads(l) for l in open(CD / args.manifest)]
    ck = torch.load(CD / args.ckpt, map_location="mps", weights_only=True)
    ck_args = ck.get("args", {})
    hidden = next(t.shape[0] for k, t in ck["connector"].items()
                  if k.endswith("projector.1.weight"))
    conn = FastFlowConnector("models/videomae-base", hidden_size=hidden,
                             pool_mode=ck_args.get("pool", "uniform"),
                             aux_head=ck_args.get("aux_head", False),
                             diff_channel=ck_args.get("diff_channel", False))
    conn.load_state_dict(ck["connector"])
    conn.to("mps").eval()

    X, y_win, groups, k_vec, durs = [], [], [], [], []
    for i, r in enumerate(rows):
        clip = str(CD / "data" / r["file"])
        import subprocess as sp
        nf = int(sp.run(["ffprobe", "-v", "error", "-count_frames",
                         "-select_streams", "v:0", "-show_entries",
                         "stream=nb_read_frames", "-of", "csv=p=0", clip],
                        capture_output=True, text=True).stdout.strip())
        fps = probe_fps(clip)
        dur = nf / fps
        V = n_slots(dur, fps, cap=args.slot_cap)
        with torch.no_grad():
            toks = conn.forward_windows(clip, V, 196, "mps", torch.bfloat16)
        feat = toks.detach().float().reshape(V, 196, -1).mean(dim=1).cpu().numpy()
        labs = np.array(slot_labels(r["episodes"], V, dur))
        vis = (labs != 0).astype(int)          # P1：槽内目标可见=1
        X.append(feat)
        y_win.append(vis)
        groups.append(i)
        k_vec.append(r["k"])
        durs.append(dur)
        print(f"[{i+1}/{len(rows)}] {Path(clip).name} V={V} dur={dur:.1f}s "
              f"visible={vis.mean():.0%}", flush=True)
        torch.mps.empty_cache()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                         cross_val_score)

    Xall = np.concatenate(X)
    yall = np.concatenate(y_win)
    gid = np.concatenate([np.full(len(x), g) for x, g in zip(X, groups)])
    # P1：GroupKFold 按 clip 分组，杜绝同 clip 泄漏
    gkf = GroupKFold(n_splits=5)
    accs = []
    for tr, te in gkf.split(Xall, yall, groups=gid):
        if len(np.unique(yall[tr])) < 2:
            continue
        lr = LogisticRegression(max_iter=2000).fit(Xall[tr], yall[tr])
        accs.append(float((lr.predict(Xall[te]) == yall[te]).mean()))
    maj = max(yall.mean(), 1 - yall.mean())
    p1 = {"acc_cv": round(float(np.mean(accs)), 4),
          "acc_folds": [round(a, 4) for a in accs],
          "majority_baseline": round(float(maj), 4),
          "n_windows": int(len(yall)), "visible_rate": round(float(yall.mean()), 4)}

    # P2：池化 token → k；对照：仅时长；置换对照
    Xp = np.stack([x.mean(axis=0) for x in X])
    yk = np.array(k_vec)
    skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)
    acc_k = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), Xp, yk,
                                          cv=skf)))
    D = np.array(durs).reshape(-1, 1)
    acc_dur = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), D, yk,
                                            cv=skf)))
    perm = []
    rng = np.random.default_rng(0)
    for _ in range(20):
        yperm = rng.permutation(yk)
        perm.append(float(np.mean(cross_val_score(LogisticRegression(max_iter=2000),
                                                  Xp, yperm, cv=skf))))
    p2 = {"acc_cv": round(acc_k, 4), "duration_only_baseline": round(acc_dur, 4),
          "permutation_mean": round(float(np.mean(perm)), 4),
          "permutation_p95": round(float(np.quantile(perm, 0.95)), 4),
          "chance": round(1 / 3, 4), "n": int(len(yk))}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probes.json").write_text(json.dumps({"P1_window_presence": p1,
                                                 "P2_global_count": p2},
                                                ensure_ascii=False, indent=2))
    print(json.dumps({"P1": p1, "P2": p2}, indent=2))


if __name__ == "__main__":
    main()
