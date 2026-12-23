"""LoRA 适配器（PEFT 配对训练，2026-10-18）。

背景：全层朴素 SFT 在真实 OOD 数据上输出分布漂移（R-sft 0/18，P3 塌缩家族）。
本模块把适配限制在低秩子空间：W' = W + scaling·B A，基座权重只读。
A/B 用 fp32 存放与计算（MPS 上 bf16 累加会漂），输出转回基座 dtype。

用法（训练/评测两侧一致）：
    apply_lora(model, rank=16, alpha=32, dropout=0.05, targets="attn", layers=0)
    load_lora_state(model, ck["lora"])
"""
import math

import torch
from torch import nn

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
_HOLDERS = ("self_attn", "mlp")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0,
                 dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        xf = self.drop(x).float()
        delta = (xf @ self.lora_a.t()) @ self.lora_b.t()
        return out + (delta * self.scaling).to(out.dtype)


def apply_lora(model, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05,
               targets: str = "attn", layers: int = 0) -> int:
    """给 Thinker 语言层挂适配器，返回替换的 Linear 数。

    layers=0 全部层，N 只挂顶部 N 层；targets ∈ {"attn", "attn_mlp"}。
    可重复调用（已包装的模块跳过），便于"先挂后载"或恢复。
    """
    names = ATTN + (MLP if targets == "attn_mlp" else ())
    blocks = list(model.model.layers)
    lo = 0 if not layers else len(blocks) - layers
    n = 0
    for i, blk in enumerate(blocks):
        if i < lo:
            continue
        for hname in _HOLDERS:
            holder = getattr(blk, hname, None)
            if holder is None:
                continue
            for t in names:
                lin = getattr(holder, t, None)
                if isinstance(lin, nn.Linear):
                    # 基座已在 MPS：新模块默认在 CPU，必须随基座设备迁移
                    setattr(holder, t, LoRALinear(lin, rank, alpha, dropout)
                            .to(device=lin.weight.device))
                    n += 1
    return n


def lora_named_parameters(model):
    return [(n, p) for n, p in model.named_parameters()
            if n.endswith(".lora_a") or n.endswith(".lora_b")]


def lora_state_dict(model):
    return {n: p.detach().cpu().clone() for n, p in lora_named_parameters(model)}


def load_lora_state(model, state) -> None:
    params = dict(lora_named_parameters(model))
    missing = [k for k in state if k not in params]
    if missing:
        raise KeyError(f"LoRA 键不匹配（{len(missing)} 个），例：{missing[:2]}")
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v)
