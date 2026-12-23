#!/usr/bin/env python3
"""presence 头 v3 数据缓存：缺席重采样扩样（3251 可用窗 → ~2000）。

v2 缓存的 1000 个随机窗缺席比例中位数是 0，而评测 clip 的缺席槽约 29%；
absent 召回 25% 的直接嫌疑是训练分布偏“全在场”。本脚本：
  - 取全部缺席比例 ≥0.20 的窗（约 700）；
  - 从其余窗随机取 1300；
  - 复用 v2 缓存的评测 clip 特征（同一 VideoMAE，无需重提）；
  - 提取六带特征 → results/presence_head_real_v3_feats.npz。

用法：.venv/bin/python3 scripts/make_head_v3_cache.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.event_symbols import slot_labels  # noqa: E402
from train_presence_head_real import band_of  # noqa: E402
from train_presence_head_real_v2 import enumerate_windows, V, WIN_S  # noqa: E402

OUT = CD / "results/presence_head_real_v3_feats.npz"
V2 = CD / "results/presence_head_real_v2_feats.npz"


def absent_frac(f0, f1, spans):
    dur = (f1 - f0) / 30.0
    vis = sum(max(0.0, min(e, dur) - max(s, 0.0)) for s, e in spans)
    return 1.0 - vis / max(dur, 1e-6)


def main():
    _, jobs = enumerate_windows()
    heavy = [j for j in jobs if absent_frac(j[1], j[2], j[3]) >= 0.20]
    print(f"可用 {len(jobs)}；缺席-heavy {len(heavy)}；复用 v2 的 1000 窗")
    z = np.load(V2, allow_pickle=True)
    bands, labels = list(z["bands_tr"]), list(z["y_tr"])

    ck = torch.load(CD / "results/unfz_run11/ckpt_final.pt", map_location="mps",
                    weights_only=True)
    from src.fast_flow import FastFlowConnector
    conn = FastFlowConnector("models/videomae-base", hidden_size=next(
        t.shape[0] for k, t in ck["connector"].items()
        if k.endswith("projector.1.weight")),
        pool_mode=ck["args"].get("pool", "uniform"),
        aux_head=ck["args"].get("aux_head", False),
        diff_channel=ck["args"].get("diff_channel", False))
    conn.load_state_dict(ck["connector"])
    conn.to("mps").eval()

    for i, (d, f0, f1, spans) in enumerate(heavy):
        try:
            bands.append(band_of(conn, d, f0, f1))
        except Exception as e:
            print(f"  [跳过] {d.name}@{f0}: {type(e).__name__} {str(e)[:60]}")
            continue
        labels.append(np.array(slot_labels(spans, V, WIN_S)))
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(heavy)}]", flush=True)

    np.savez(OUT, bands_tr=np.array(bands, dtype=object),
             y_tr=np.array(labels, dtype=object),
             bands_ev=z["bands_ev"], y_ev=z["y_ev"])
    print(f"缓存 → {OUT}；训练窗 {len(bands)}（新增 heavy {len(bands)-1000}）；"
          f"评测 clip {len(z['bands_ev'])}")


if __name__ == "__main__":
    main()
