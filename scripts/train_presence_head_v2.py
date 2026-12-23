#!/usr/bin/env python3
"""presence 头 v2：边沿带空间池化（nogap 攻坚的剩余瓶颈，2026-10-13）。

v1 症状：槽 65%/edge 召回 84% 但簇正确率仅 20/30——"球贴边"是空间属性，
而 forward_windows 的 196-token 池化把 (t,h,w) 网格混掉。

v2 设计：
  - 特征支路独立（不动连接器权重——arm2 的 LLM 已与现连接器对齐）：
    VideoMAE 原始输出 (V, 8,14,14, 768) → 六空间带池化
    [左/右/上/下边带 · 中心 · 全均值] → (V, 6×768)
  - 拼接 v1 特征（投影后窗口均值 3584）与 [t-1,t,t+1] 上下文；
  - 训练数据扩到全部有 episodes 的片段（v4 训练 420 + nogap 扩产 180），
    v4 留验 60 保持 held-out。

用法：.venv/bin/python3 scripts/train_presence_head_v2.py [--variants]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))

from src.fast_flow import FastFlowConnector  # noqa: E402
from train_presence_head import slot_labels  # noqa: E402


def window_frames(clip: str, V: int, n_frames: int = 16):
    """与 forward_windows 完全一致的解码/分窗（复刻，避免动验证过的连接器）。"""
    import av
    import numpy as np
    from torchvision import transforms
    KINETIC_MEAN, KINETIC_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    c = av.open(clip)
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    tf = transforms.Compose([
        transforms.ToTensor(), transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(KINETIC_MEAN, KINETIC_STD)])
    bounds = np.linspace(0, len(frames), V + 1).round().astype(int)
    wins = []
    for v in range(V):
        seg = frames[bounds[v]:bounds[v + 1]] or frames[-1:]
        idx = np.linspace(0, len(seg) - 1, n_frames).round().astype(int)
        wins.append(torch.stack([tf(seg[i]) for i in idx]))
    return torch.stack(wins)  # (V, T, C, H, W)


def band_pool(feat_t: torch.Tensor) -> torch.Tensor:
    """(T,H,W,d) → 六带均值拼接 (6d,)：左右上下边带×中心×全均值。"""
    bands = [feat_t[:, :, 0:2].mean(dim=(0, 1, 2)),      # 左
             feat_t[:, :, 12:14].mean(dim=(0, 1, 2)),    # 右
             feat_t[:, 0:2].mean(dim=(0, 1, 2)),         # 上
             feat_t[:, 12:14].mean(dim=(0, 1, 2)),       # 下
             feat_t[:, 6:9, 6:9].mean(dim=(0, 1, 2)),    # 中心
             feat_t.mean(dim=(0, 1, 2))]                 # 全均值
    return torch.cat(bands)


def extract(conn: FastFlowConnector, clip: str, V: int, device):
    """返回 (band(V,6·768), proj(V,3584))——proj 走 forward_windows 原路径。"""
    x = window_frames(clip, V).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        raw = conn.videomae(x).last_hidden_state        # (V, T*H*W, d)
        gT, gH, gW = conn.grid_t * 2, conn.grid_h * 2, conn.grid_w * 2
        d = raw.shape[-1]
        grid = raw.reshape(V, gT, gH, gW, d)
        band = torch.stack([band_pool(grid[v]) for v in range(V)])  # (V, 6d)
        fast = conn.forward_windows(clip, V, 196, device, torch.bfloat16)
        proj = fast.float().reshape(V, 196, -1).mean(dim=1)          # (V, hidden)
    return band.cpu().numpy(), proj.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/unfz_run11/ckpt_final.pt")
    ap.add_argument("--feat-cache", default="results/presence_head_v2_feats.npz")
    ap.add_argument("--out", default="results/presence_head_v2.pt")
    args = ap.parse_args()

    cache = Path(args.feat_cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        bands, projs, labels = list(z["bands"]), list(z["projs"]), list(z["labels"])
        print(f"特征缓存命中 {len(labels)} 片段")
    else:
        ck = torch.load(args.ckpt, map_location="mps", weights_only=True)
        ck_args = ck.get("args", {})
        hidden = next(t.shape[0] for k, t in ck["connector"].items()
                      if k.endswith("projector.1.weight"))
        conn = FastFlowConnector("models/videomae-base", hidden_size=hidden,
                                 pool_mode=ck_args.get("pool", "uniform"),
                                 aux_head=ck_args.get("aux_head", False),
                                 diff_channel=ck_args.get("diff_channel", False))
        conn.load_state_dict(ck["connector"])
        conn.to("mps").eval()

        eval_files = {json.loads(l)["file"] for l in
                      open(CD / "data/count_v4/manifest_eval.jsonl")}
        rows = [json.loads(l) for l in open(CD / "data/count_v4/manifest.jsonl")]
        rows += [json.loads(l) for l in open(CD / "data/count_v4/manifest_nogap_extra.jsonl")]
        rows += [json.loads(l) for l in open(CD / "data/count_v4/manifest_eval.jsonl")]
        bands, projs, labels = [], [], []
        t0 = time.time()
        for i, r in enumerate(rows):
            clip = str(CD / "data" / r["file"])
            try:
                import av
                c = av.open(clip)
                nf = sum(1 for _ in c.decode(video=0))
                c.close()
                dur = nf / 24.0
                V = max(1, min(16, round(dur * 2)))
                b, p = extract(conn, clip, V, "mps")
                bands.append(b)
                projs.append(p)
                labels.append({"file": r["file"], "kind": r["kind"], "k": r["k"],
                               "V": V, "slots": slot_labels(r["episodes"], V, dur),
                               "is_eval": r["file"] in eval_files})
                if (i + 1) % 60 == 0:
                    print(f"  [{i+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                print(f"  [跳过] {r['file']}: {type(e).__name__}: {str(e)[:60]}", flush=True)
        np.savez(cache, bands=np.array(bands, dtype=object),
                 projs=np.array(projs, dtype=object),
                 labels=np.array(labels, dtype=object))

    # ===== 变体对比：proj-only(v1 复刻) / band-only / band+proj，均带上下文 =====
    def ctx_stack(feats):
        out = []
        for f in feats:
            n = len(f)
            out.append(np.stack([np.concatenate(
                [f[max(0, min(n - 1, t + c))] for c in (-1, 0, 1)]) for t in range(n)]))
        return out

    eval_mask = [L["is_eval"] for L in labels]
    variants = {"proj(v1复刻)": ctx_stack(projs),
                "band": ctx_stack(bands),
                "band+proj": ctx_stack([np.concatenate([b, p], 1)
                                        for b, p in zip(bands, projs)])}
    best = None
    for name, X_all in variants.items():
        X_tr = np.concatenate([x for x, e in zip(X_all, eval_mask) if not e])
        y_tr = np.concatenate([np.array(L["slots"]) for L, e in zip(labels, eval_mask) if not e])
        X_te = np.concatenate([x for x, e in zip(X_all, eval_mask) if e])
        y_te = np.concatenate([np.array(L["slots"]) for L, e in zip(labels, eval_mask) if e])
        dev = "mps"
        head = torch.nn.Sequential(
            torch.nn.Linear(X_tr.shape[1], 256), torch.nn.GELU(),
            torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        Xt = torch.tensor(X_tr, dtype=torch.float32, device=dev)
        yt = torch.tensor(y_tr, dtype=torch.long, device=dev)
        Xe = torch.tensor(X_te, dtype=torch.float32, device=dev)
        w = torch.tensor([1.0, 0.6, 2.0], device=dev)
        for _ in range(600):
            idx = torch.randint(0, len(yt), (1024,), device=dev)
            loss = torch.nn.functional.cross_entropy(head(Xt[idx]), yt[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = head(Xe).argmax(-1).cpu().numpy()
        acc = float((pred == y_te).mean())
        recs = {c: float((pred[y_te == c] == c).mean()) for c in (0, 1, 2)}
        # 簇计数正确率（对齐 A_report 归因口径）
        ok = {"count_gap": [0, 0], "count_nogap": [0, 0]}
        ptr = 0
        for f, L in zip(X_all, labels):
            n = L["V"]
            if L["is_eval"]:
                p = pred[ptr:ptr + n]; ptr += n
                if L["kind"] == "count_gap":
                    runs = in_run = rl = 0
                    for b in list(p != 0) + [False]:
                        if b: in_run = True; rl += 1
                        else:
                            if in_run and rl >= 2: runs += 1
                            in_run = False; rl = 0
                    cnt = runs
                else:
                    clusters = sum(1 for j, ch in enumerate(p) if ch == 2 and (j == 0 or p[j-1] != 2))
                    cnt = max(1, clusters - 1)
                ok[L["kind"]][0] += (cnt == L["k"]); ok[L["kind"]][1] += 1
        cc = f"gap {ok['count_gap'][0]}/{ok['count_gap'][1]} nogap {ok['count_nogap'][0]}/{ok['count_nogap'][1]}"
        print(f"{name:12s} 槽acc={acc:.1%} absent={recs[0]:.0%} present={recs[1]:.0%} "
              f"edge={recs[2]:.0%} | 簇计数: {cc}")
        if best is None or acc > best[1]:
            best = (name, acc, head, X_all)

    name, acc, head, X_all = best
    torch.save({"head": head.state_dict(), "variant": name,
                "in_dim": head[0].in_features, "ctx": 1, "bands": True,
                "classes": ["absent", "present", "edge"], "slot_acc": acc},
               args.out)
    print(f"\n最优变体 {name}（槽 {acc:.1%}）→ {args.out}")


if __name__ == "__main__":
    main()
