"""A-arm1 事件符号侧信道：episode 结构 → 每秒一符的离散时间线。

机理链（A_diag × B 系列）：episode 信息在连接器 token 里局部可探（读出失败）
→ 显式化为离散可数符号（count_obj 100% 存在性证明：离散即满分）。
符号表（ASCII 单字符，避开 MCQ 字母）：'#'=在场 '.'=不在 '|'=切换
（槽内含 episode 边界；nogap 连续在场时 = 回绕事件）。

两种时间线来源：
  gt   训练期：v4 episodes 构造即知（可加翻转噪声抗头误差）
  head 评测期：presence 头对连接器 1s 窗特征的预测（results/presence_head.pt）
"""
import random

import numpy as np
import torch

SYM = {0: ".", 1: "#", 2: "|"}
TIMELINE_NOTE = "方块运动槽标记（每半秒一符：#在场 .=不在 |=画面切换）："


def slot_labels(episodes, V, dur):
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


def timeline_gt(episodes, V, dur, rng: random.Random | None = None,
                flip_p: float = 0.0) -> str:
    """GT 时间线（可选槽级翻转噪声：训练抗头误差）。"""
    labs = slot_labels(episodes, V, dur)
    if rng is not None and flip_p > 0:
        labs = [rng.choice([0, 1, 2]) if rng.random() < flip_p else v for v in labs]
    return "".join(SYM[v] for v in labs)


def n_slots(dur: float, fps: float = 24.0, cap: int = 16) -> int:
    """0.5s 槽（1s 槽下 k=3 的 6 边界几乎每槽一个，时间线退化为全 '|'）。
    fps/cap 可参数化：真实视频 30fps、clip 长达 25s 时 cap 需放宽。"""
    return max(1, min(cap, round(dur * 2)))


def probe_fps(clip_path: str) -> float:
    """容器实际帧率（ffprobe r_frame_rate），供非 24fps 素材的时间线对齐。"""
    import subprocess as _sp
    out = _sp.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                   "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0",
                   str(clip_path)], capture_output=True, text=True).stdout.strip()
    try:
        num, den = out.split("/")
        return float(num) / float(den or 1)
    except Exception:
        return 24.0


def _bands_from_vm(vm, clip_path: str, V: int, device, gT: int, gH: int, gW: int):
    """六带池化（vm 可为连接器的 videomae，或头专用的微调副本）。"""
    import numpy as _np
    import torch as _t
    from torchvision import transforms as _tf
    import av as _av
    KM, KS = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    c = _av.open(clip_path)
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    tf_ = _tf.Compose([_tf.ToTensor(), _tf.Resize((224, 224), antialias=True),
                       _tf.Normalize(KM, KS)])
    bounds = _np.linspace(0, len(frames), V + 1).round().astype(int)
    wins = []
    for v in range(V):
        seg = frames[bounds[v]:bounds[v + 1]] or frames[-1:]
        idx = _np.linspace(0, len(seg) - 1, 16).round().astype(int)
        wins.append(_t.stack([tf_(seg[i]) for i in idx]))
    x = _t.stack(wins).to(device=device, dtype=_t.float32)
    with _t.no_grad():
        raw = vm(x).last_hidden_state
        grid = raw.reshape(V, gT, gH, gW, raw.shape[-1])
        bands = _t.stack([_t.cat([
            grid[v][:, :, 0:2].mean(dim=(0, 1, 2)), grid[v][:, :, 12:14].mean(dim=(0, 1, 2)),
            grid[v][:, 0:2].mean(dim=(0, 1, 2)), grid[v][:, 12:14].mean(dim=(0, 1, 2)),
            grid[v][:, 6:9, 6:9].mean(dim=(0, 1, 2)), grid[v].mean(dim=(0, 1, 2)),
        ]) for v in range(V)])
    return bands.cpu().numpy()


def band_features(connector, clip_path: str, V: int, device):
    """v2 头特征：VideoMAE 原始输出的六空间带池化（与 train_presence_head_v2
    一致——"球贴边"是空间属性，196-token 池化把网格混掉是其 v1 症状）。"""
    return _bands_from_vm(connector.videomae, clip_path, V, device,
                          connector.grid_t * 2, connector.grid_h * 2,
                          connector.grid_w * 2)


_FT_VM = {}


def _ft_videomae(head_path: str, ck: dict, device):
    """头专用微调编码器的独立副本（reader 的 connector 不动）。"""
    key = (str(head_path), str(device))
    if key in _FT_VM:
        return _FT_VM[key]
    from pathlib import Path
    from transformers import VideoMAEModel
    root = Path(__file__).resolve().parents[1]
    vm = VideoMAEModel.from_pretrained(str(root / "models/videomae-base"))
    k = int(ck["ft_blocks"])
    for i, blk in enumerate(list(vm.encoder.layer)[-k:]):
        blk.load_state_dict(ck["videomae_blocks"][str(i)])
    vm.to(device).eval()
    for p in vm.parameters():
        p.requires_grad_(False)
    _FT_VM[key] = vm
    return vm


def timeline_head(connector, head_path: str, clip_path: str, device="mps",
                  slot_cap: int | None = None) -> str:
    """头预测时间线（自动分派 v1 投影特征 / v2 边沿带特征）。
    slot_cap 覆盖 checkpoint 槽上限（槽长再对齐实验：真实 50 槽重切回训练期 16 槽）。"""
    import av
    ck = torch.load(head_path, map_location=device, weights_only=True)
    head = torch.nn.Sequential(
        torch.nn.Linear(ck["in_dim"], 256), torch.nn.GELU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)
    ).to(device)
    head.load_state_dict(ck["head"])
    head.eval()
    c = av.open(clip_path)
    nf = sum(1 for _ in c.decode(video=0))
    c.close()
    fps = probe_fps(clip_path)
    dur = nf / fps
    V = n_slots(dur, fps, cap=slot_cap or ck.get("slot_cap", 16))
    if ck.get("ft_blocks"):
        vm = _ft_videomae(head_path, ck, device)
        slot = _bands_from_vm(vm, clip_path, V, device, 8, 14, 14)
    elif ck.get("bands"):
        slot = band_features(connector, clip_path, V, device)
    else:
        with torch.no_grad():
            toks = connector.forward_windows(clip_path, V, 196, device, torch.bfloat16)
        slot = toks.float().reshape(V, 196, -1).mean(dim=1).cpu().numpy()
    ctx = ck.get("ctx", 0)
    if ck.get("delta"):
        mode = ck.get("mode", "d1")
        rows = []
        for t in range(V):
            a = slot[max(0, min(V - 1, t - 1))]
            b = slot[t]
            c = slot[max(0, min(V - 1, t + 1))]
            if mode == "ad1":
                rows.append(np.concatenate([a, b, c, np.abs(b - a), np.abs(c - b)]))
            else:
                rows.append(np.concatenate([a, b, c, b - a, c - b]))
        slot = np.stack(rows)
    elif ctx == 2:
        slot = np.stack([np.concatenate(
            [slot[max(0, min(V - 1, t + c))] for c in range(-2, 3)])
            for t in range(V)])
    elif ctx:
        slot = np.stack([np.concatenate(
            [slot[max(0, min(V - 1, t + c))] for c in (-ctx, 0, ctx)])
            for t in range(V)])
    with torch.no_grad():
        pred = head(torch.tensor(slot, dtype=torch.float32,
                                 device=next(head.parameters()).device)
                    ).argmax(-1).cpu().numpy()
    return "".join(SYM[int(v)] for v in pred)


def collapse_edges(timeline: str) -> str:
    """头输出的相邻 edge 簇塌缩为单 '|'（nogap 诊断：头把一次回绕标成
    '|||'，模型训练分布是 GT 单 pipe——塌缩对齐两分布；GT 式时间线上
    几乎无相邻 pipe，近似恒等）。"""
    out = []
    for ch in timeline:
        if ch == "|" and out and out[-1] == "|":
            continue
        out.append(ch)
    return "".join(out)


def append_timeline(prompt: str, timeline: str) -> str:
    return f"{prompt}\n{TIMELINE_NOTE}{timeline}"
