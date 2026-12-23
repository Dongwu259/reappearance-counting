#!/usr/bin/env python3
"""presence 头 v2 配方在真实视频上的重训（阶段一 R-sym-deploy 的检测器半边）。

数据：VOT-LT 全序列切 8s 子窗（30fps，V=16 槽），槽标签=src.event_symbols.slot_labels
（GT 框 NaN=缺席；<0.4s 闪断合并）。与 18 条评测 clip 重叠的子窗全部剔除（防泄漏）。
配方 = v2 获胜臂 band-only（六带池化，独立特征支路不动连接器），ctx=1，类别权重
[1, 0.6, 2]。产物带 slot_cap=50（真实 clip 长达 25s）。

用法：.venv/bin/python3 scripts/train_presence_head_real.py
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.event_symbols import probe_fps, slot_labels  # noqa: E402
from train_presence_head_v2 import band_pool  # noqa: E402

RAW = CD / "data/votlt_raw"
WIN_S, FPS, V = 8.0, 30.0, 16
MAX_TRAIN_WIN = 320


def _runs(flags, value):
    segs, s = [], None
    for i, v in enumerate(flags):
        if v == value and s is None:
            s = i
        elif v != value and s is not None:
            segs.append((s, i))
            s = None
    if s is not None:
        segs.append((s, len(flags)))
    return segs


def band_windows(frames, count):
    """frames(list of HxWxW rgb) → (count,16,3,224,224)，与 forward_windows 解码一致。"""
    import torch
    from torchvision import transforms
    KM, KS = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Resize((224, 224), antialias=True),
                             transforms.Normalize(KM, KS)])
    bounds = np.linspace(0, len(frames), count + 1).round().astype(int)
    wins = []
    for v in range(count):
        seg = frames[bounds[v]:bounds[v + 1]] or frames[-1:]
        idx = np.linspace(0, len(seg) - 1, 16).round().astype(int)
        wins.append(torch.stack([tf(seg[i]) for i in idx]))
    return torch.stack(wins)


def seq_frames(seq_dir, f0, f1):
    from PIL import Image
    files = sorted(seq_dir.glob("*.jpg"))
    return [np.asarray(Image.open(files[i])) for i in range(f0, min(f1, len(files)))]


def band_of(conn, seq_dir, f0, f1):
    frames = seq_frames(seq_dir, f0, f1)
    x = band_windows(frames, V).to(device="mps", dtype=torch.float32)
    with torch.no_grad():
        raw = conn.videomae(x).last_hidden_state
        gT, gH, gW = conn.grid_t * 2, conn.grid_h * 2, conn.grid_w * 2
        grid = raw.reshape(V, gT, gH, gW, raw.shape[-1])
        band = torch.stack([band_pool(grid[v]) for v in range(V)])
    return band.cpu().numpy()


def band_of_clip(conn, clip, count):
    import av
    c = av.open(clip)
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    x = band_windows(frames, count).to(device="mps", dtype=torch.float32)
    with torch.no_grad():
        raw = conn.videomae(x).last_hidden_state
        gT, gH, gW = conn.grid_t * 2, conn.grid_h * 2, conn.grid_w * 2
        grid = raw.reshape(count, gT, gH, gW, raw.shape[-1])
        band = torch.stack([band_pool(grid[v]) for v in range(count)])
    return band.cpu().numpy()


def ctx_stack(feats):
    out = []
    for f in feats:
        n = len(f)
        out.append(np.stack([np.concatenate(
            [f[max(0, min(n - 1, t + c))] for c in (-1, 0, 1)]) for t in range(n)]))
    return out


def main():
    manifest = [json.loads(l) for l in open(CD / "data/realcount_v1/manifest_eval.jsonl")]
    eval_spans = {}
    for r in manifest:
        eval_spans.setdefault(r["seq"], []).append(tuple(r["window"]))

    seqs = sorted(d for d in RAW.iterdir() if d.is_dir() and (d / "groundtruth.txt").exists())
    train_jobs = []
    for d in seqs:
        gt = (d / "groundtruth.txt").read_text().strip().split("\n")
        pres = [0 if any(v.lower() == "nan" for v in l.replace(",", " ").split()[:4])
                else 1 for l in gt]
        w = int(WIN_S * FPS)
        for f0 in range(0, len(pres) - w // 2, w):
            f1 = min(f0 + w, len(pres))
            if f1 - f0 < w // 2:
                continue
            if any(not (f1 <= s0 or f0 >= s1) for s0, s1 in eval_spans.get(d.name, [])):
                continue
            flags = list(pres[f0:f1])
            for s, e in _runs(flags, 0):
                if e - s < 12:
                    for i in range(s, e):
                        flags[i] = 1
            spans = [[s / FPS, e / FPS] for s, e in _runs(flags, 1) if e - s >= 12]
            if spans:
                train_jobs.append((d, f0, f1, spans))
    random.seed(0)
    random.shuffle(train_jobs)
    train_jobs = train_jobs[:MAX_TRAIN_WIN]
    print(f"训练子窗 {len(train_jobs)}（{len({d.name for d, _, _, _ in train_jobs})} 序列）")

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

    bands_tr, y_tr = [], []
    for i, (d, f0, f1, spans) in enumerate(train_jobs):
        try:
            bands_tr.append(band_of(conn, d, f0, f1))
        except Exception as e:
            print(f"  [跳过] {d.name}@{f0}: {type(e).__name__} {str(e)[:60]}")
            continue
        y_tr.append(np.array(slot_labels(spans, V, WIN_S)))
        if (i + 1) % 40 == 0:
            print(f"  [{i+1}/{len(train_jobs)}]", flush=True)

    X_tr = np.concatenate(ctx_stack(bands_tr))
    y_all = np.concatenate(y_tr)
    print("训练槽样本:", X_tr.shape, "分布:", np.bincount(y_all, minlength=3))

    dev = "mps"
    head = torch.nn.Sequential(torch.nn.Linear(X_tr.shape[1], 256), torch.nn.GELU(),
                               torch.nn.Dropout(0.2),
                               torch.nn.Linear(256, 3)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=dev)
    yt = torch.tensor(y_all, dtype=torch.long, device=dev)
    w = torch.tensor([1.0, 0.6, 2.0], device=dev)
    for _ in range(800):
        idx = torch.randint(0, len(yt), (1024,), device=dev)
        loss = torch.nn.functional.cross_entropy(head(Xt[idx]), yt[idx], weight=w)
        opt.zero_grad(); loss.backward(); opt.step()

    hit, tot, per = 0, 0, {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    for r in manifest:
        clip = str(CD / "data" / r["file"])
        import av
        c = av.open(clip)
        nf = sum(1 for _ in c.decode(video=0))
        c.close()
        dur = nf / probe_fps(clip)
        Vc = max(1, min(50, round(dur * 2)))
        b = band_of_clip(conn, clip, Vc)
        labs = np.array(slot_labels(r["episodes"], Vc, dur))
        f_ctx = np.stack([np.concatenate(
            [b[max(0, min(Vc - 1, t + cc))] for cc in (-1, 0, 1)]) for t in range(Vc)])
        with torch.no_grad():
            pred = head(torch.tensor(f_ctx, dtype=torch.float32,
                                     device=dev)).argmax(-1).cpu().numpy()
        hit += int((pred == labs).sum()); tot += Vc
        for c in (0, 1, 2):
            per[c][1] += int((labs == c).sum())
            per[c][0] += int(((pred == c) & (labs == c)).sum())
        print(f"  [留验] {Path(clip).name} acc={((pred == labs).mean()):.0%}")
    acc = hit / max(1, tot)
    print(f"\n真实留验槽 acc={acc:.1%}（n={tot}）| " +
          " ".join(f"{c}:{per[c][0]}/{per[c][1]}" for c in (0, 1, 2)))
    torch.save({"head": head.state_dict(), "variant": "band(real)",
                "in_dim": head[0].in_features, "ctx": 1, "bands": True,
                "slot_cap": 50, "classes": ["absent", "present", "edge"],
                "slot_acc": acc},
               CD / "results/presence_head_real.pt")
    print("→ results/presence_head_real.pt")


if __name__ == "__main__":
    main()
