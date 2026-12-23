#!/usr/bin/env python3
"""v3b ctx1_abs16 的 3 个 seed 分别保存，供端到端稳健性检查。"""
import sys
from pathlib import Path

import numpy as np
import torch

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD))
sys.path.insert(0, str(CD / "scripts"))
from train_presence_head_real_v3 import make_feats, eval_head  # noqa: E402

CACHE = CD / "results/presence_head_real_v3_feats.npz"
OUT = CD / "results/presence_heads_v3b"


def main():
    z = np.load(CACHE, allow_pickle=True)
    Btr, Ytr = list(z["bands_tr"]), list(z["y_tr"])
    Bev, Yev = list(z["bands_ev"]), list(z["y_ev"])
    X = np.concatenate([make_feats(b, "ctx1") for b in Btr])
    y = np.concatenate(Ytr).astype(np.int64)
    print("X", X.shape, "dist", np.bincount(y, minlength=3))
    dev = "mps"
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.long, device=dev)
    w = torch.tensor([16.0, 0.6, 2.0], device=dev)
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        head = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(),
            torch.nn.Dropout(0.2), torch.nn.Linear(256, 3)).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        g = torch.Generator().manual_seed(seed)
        for _ in range(2000):
            idx = torch.randint(0, len(yt), (1024,), generator=g).to(dev)
            loss = torch.nn.functional.cross_entropy(head(Xt[idx]), yt[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = eval_head(head, Bev, Yev, dev, "ctx1")
        tag = f"v3b_ctx1_abs16_seed{seed}"
        torch.save({"head": head.state_dict(), "variant": tag,
                    "in_dim": X.shape[1], "ctx": 1, "delta": False, "bands": True,
                    "slot_cap": 50, "classes": ["absent", "present", "edge"],
                    "slot_acc": m["slot_acc"], "absent": m["absent"],
                    "edge": m["edge"], "seed": seed},
                   OUT / f"{tag}.pt")
        print(f"seed{seed} slot={m['slot_acc']:.3f} absent={m['absent']:.3f} "
              f"edge={m['edge']:.3f} run2={m['count_run2']}", flush=True)


if __name__ == "__main__":
    main()
