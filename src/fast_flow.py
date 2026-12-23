"""M1 快流连接器：VideoMAE tubelet 编码 → 池化 → 时间嵌入 → 投影到 LLM 隐空间。

输入：代理视频路径（6fps/224px）+ 目标 token 数（由 processor 对代理视频算出的网格决定）
输出：(n_tokens, hidden_size) 的嵌入，将被 masked_scatter 进代理视频的 vision 占位符位置
"""
import math

import av
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

KINETIC_MEAN = (0.485, 0.456, 0.406)
KINETIC_STD = (0.229, 0.224, 0.225)


def load_frames(path: str, n_frames: int = 16) -> torch.Tensor:
    """解码视频并均匀采样 n_frames 帧，输出 (C, T, H, W)，已归一化。"""
    container = av.open(path)
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    if not frames:
        raise ValueError(f"空视频: {path}")
    idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    picked = [frames[i] for i in idx]
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(KINETIC_MEAN, KINETIC_STD),
    ])
    return torch.stack([tf(f) for f in picked])  # (T, C, H, W)，VideoMAE 的期望布局


def adaptive_pool_tokens(feats: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """(N, d) → (n_tokens, d)。降采样用分段均值；上采样用线性插值索引。

    MPS 的 adaptive_avg_pool 不支持非整除，手写。注意空桶（N < n_tokens 的分段均值会
    除零产生 NaN）——上采样必须走索引路径。
    """
    N = feats.shape[0]
    if N == n_tokens:
        return feats
    if N < n_tokens:
        idx = torch.linspace(0, N - 1, n_tokens, device=feats.device).long()
        return feats[idx]
    if N % n_tokens == 0:
        return feats.view(n_tokens, N // n_tokens, -1).mean(dim=1)
    idx = (torch.arange(N, device=feats.device) * n_tokens // N).clamp_(max=n_tokens - 1)
    out = torch.zeros(n_tokens, feats.shape[-1], device=feats.device, dtype=feats.dtype)
    cnt = torch.zeros(n_tokens, device=feats.device, dtype=feats.dtype)
    out.index_add_(0, idx, feats)
    cnt.index_add_(0, idx, torch.ones(N, device=feats.device, dtype=feats.dtype))
    return out / cnt.unsqueeze(1)


def sinusoidal_time_embedding(t_norm: torch.Tensor, dim: int) -> torch.Tensor:
    """t_norm: (T,) 归一化时间 [0,1] → (T, dim) 正弦嵌入。"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32,
                                                      device=t_norm.device) / half)
    ang = t_norm[:, None].float() * freqs[None, :]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class DiffNet(nn.Module):
    """帧差运动编码器（背侧通路）：相邻帧 RGB 差 → 轻量 CNN → 时间运动 token。

    动机（M1 run5 诊断）：冻结 VideoMAE 的内容语义特征无法分离几何类转场——
    几何转场的本质信号在相邻帧差（wipe 的移动边界），需独立通路直接编码。
    全新参数、无预训练依赖、无 OOD 问题。
    """

    def __init__(self, d: int = 768):
        super().__init__()
        self.stem = nn.Sequential(          # 224 → 56 → 14 → 7
            nn.Conv2d(3, 32, 8, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=4, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.proj = nn.Linear(128 * 7 * 7, d)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (T, C, H, W) → (T-1, d) 逐时间步运动 token。"""
        diffs = (frames[1:] - frames[:-1]).abs()
        f = self.stem(diffs)
        return self.proj(f.flatten(1))


class FastFlowConnector(nn.Module):
    """VideoMAE（冻结）+ 池化 + 时间嵌入 + 线性投影。

    pool_mode:
      - "uniform": 均匀池化（v0，基线用——会抹掉空间几何）
      - "grid":    结构化网格池化：8x14x14 --2x降采样--> 4x7x7 带三维位置嵌入，
                   再温和自适应到目标 token 数。保留"变化发生在画面哪个方向"的信息。
    """

    def __init__(self, videomae_path: str, hidden_size: int = 3584,
                 n_frames: int = 16, unfreeze_blocks: int = 0, pool_mode: str = "grid",
                 n_types: int = 9, aux_head: bool = False, diff_channel: bool = False):
        super().__init__()
        from transformers import VideoMAEModel
        self.videomae = VideoMAEModel.from_pretrained(videomae_path)
        self.videomae.requires_grad_(False)
        if unfreeze_blocks > 0:  # 注意 [-0:] 会取全列表，必须显式判断
            for blk in list(self.videomae.encoder.layer)[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        self.n_frames = n_frames
        self.pool_mode = pool_mode
        d = self.videomae.config.hidden_size  # 768
        self.grid_t, self.grid_h, self.grid_w = n_frames // 2 // 2, 14 // 2, 14 // 2  # 4x7x7
        self.pos_proj = nn.Linear(d, d)  # 三维位置嵌入的适配层（仅 grid 模式）
        self.projector = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, hidden_size),
        )
        self.time_proj = nn.Linear(d, hidden_size)
        # 帧差运动通道（run6 起）：门控融合到内容网格特征
        self.diff_channel = diff_channel
        if diff_channel:
            self.diff_net = DiffNet(d)
            self.diff_gate = nn.Linear(d, d)
        # 辅助类型头：对池化后的快流特征直接做转场分类监督（run5 起），
        # 逼特征层编码类型判别信息（几何类转场在纯 LLM SFT 下学不出来）
        self.aux_head = aux_head
        self.type_head = nn.Linear(d, n_types) if aux_head else None
        self.last_logits = None  # 每次 forward 更新，训练循环取用

    def _grid_pool(self, feats: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """全分辨率网格 + 三维位置嵌入 + 温和自适应池化。

        实测代理视频的 vision token 数约 1152（≈1568 的温和降采样），
        因此不做粗降采样，直接在 8x14x14 全网格上加 (t,h,w) 位置嵌入——
        保留"变化发生在画面哪个方向"的几何信息，这正是 v0 均匀池化丢掉的东西。
        """
        T, H, W = self.grid_t * 2, self.grid_h * 2, self.grid_w * 2  # 8x14x14
        d = feats.shape[-1]
        g = feats.view(T * H * W, d)  # 展平序即 (t,h,w) 字典序，相邻 token 空间相邻
        t = torch.arange(T, device=feats.device, dtype=torch.float32) / T
        h = torch.arange(H, device=feats.device, dtype=torch.float32) / H
        w = torch.arange(W, device=feats.device, dtype=torch.float32) / W
        pe = (sinusoidal_time_embedding(t, d)[:, None, None]
              + sinusoidal_time_embedding(h, d)[None, :, None]
              + sinusoidal_time_embedding(w, d)[None, None, :])          # (T,H,W,d)
        g = g + self.pos_proj(pe.to(g.dtype).reshape(T * H * W, d))
        return adaptive_pool_tokens(g, n_tokens)

    def forward(self, proxy_path: str, n_tokens: int, device, dtype) -> torch.Tensor:
        x = load_frames(proxy_path, self.n_frames).to(device=device, dtype=torch.float32)
        feats = self.videomae(x.unsqueeze(0)).last_hidden_state[0]  # (T*H*W, d)，此配置无 CLS
        if self.diff_channel:  # 帧差运动门控融合（在位置嵌入与池化之前）
            motion = self.diff_net(x)                                # (T-1, d)
            motion_full = adaptive_pool_tokens(motion, feats.shape[0])  # 对齐内容网格长度
            feats = feats + torch.sigmoid(self.diff_gate(motion_full)) * motion_full
        if self.pool_mode == "grid":
            pooled = self._grid_pool(feats, n_tokens)            # 结构化，保几何
        else:
            pooled = adaptive_pool_tokens(feats, n_tokens)       # 均匀（v0 基线）
        emb = self.projector(pooled)
        # 时间嵌入：池化后第 i 个 token 的时间中心
        t = (torch.arange(n_tokens, device=device, dtype=torch.float32) + 0.5) / n_tokens
        temb = sinusoidal_time_embedding(t, self.videomae.config.hidden_size).to(device)
        emb = emb + self.time_proj(temb.to(emb.dtype))
        if self.aux_head:
            self.last_logits = self.type_head(pooled.mean(dim=0))  # (n_types,)
        return emb.to(dtype)                                     # (n_tokens, hidden)

    def forward_windows(self, proxy_path: str, V: int, tpr: int, device, dtype) -> torch.Tensor:
        """M2-1 统一 token 流：按窗口出特征，(V*tpr, hidden)。

        代理视频均分 V 窗（对应 V 个虚拟帧行），每窗独立采样 n_frames 帧 →
        VideoMAE 批量编码 → 每窗网格池化到 tpr 个 token + 窗内时间嵌入。
        权重与 forward 完全共享（每窗复用同一套投影/门控），支持热启动。
        """
        container = av.open(proxy_path)
        frames = []
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
        container.close()
        if not frames:
            raise ValueError(f"空视频: {proxy_path}")
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224), antialias=True),
            transforms.Normalize(KINETIC_MEAN, KINETIC_STD),
        ])
        bounds = np.linspace(0, len(frames), V + 1).round().astype(int)
        wins = []
        for v in range(V):
            seg = frames[bounds[v]:bounds[v + 1]] or frames[-1:]  # 空窗保护
            idx = np.linspace(0, len(seg) - 1, self.n_frames).round().astype(int)
            wins.append(torch.stack([tf(seg[i]) for i in idx]))   # (n_frames,C,H,W)
        x = torch.stack(wins).to(device=device, dtype=torch.float32)  # (V,T,C,H,W)＝VideoMAE 期望的 (B,T,C,H,W)

        feats = self.videomae(x).last_hidden_state                # (V, T*H*W, d) 批量
        outs, pooled_all = [], []
        for v in range(V):
            f = feats[v]
            if self.diff_channel:
                motion = self.diff_net(x[v])                      # (T-1, d)
                motion_full = adaptive_pool_tokens(motion, f.shape[0])
                f = f + torch.sigmoid(self.diff_gate(motion_full)) * motion_full
            pooled = (self._grid_pool(f, tpr) if self.pool_mode == "grid"
                      else adaptive_pool_tokens(f, tpr))
            emb = self.projector(pooled)
            t = (torch.arange(tpr, device=device, dtype=torch.float32) + 0.5) / tpr
            temb = sinusoidal_time_embedding(t, self.videomae.config.hidden_size)
            emb = emb + self.time_proj(temb.to(emb.dtype))
            outs.append(emb)
            pooled_all.append(pooled)
        if self.aux_head:
            self.last_logits = self.type_head(torch.cat(pooled_all, 0).mean(dim=0))
        return torch.cat(outs, 0).to(dtype)                       # (V*tpr, hidden)
