#!/usr/bin/env python3
"""P1 论文图表生成：Fig1-4（docs/paper/figures/*.png，300dpi，设计宽度 6.5in=版心宽）。

数据来源（全部可溯源）：
  - Fig1a/1b：results/eval_count_v4/{run11,abase,arm0,arm1_head,arm2_headv2}/records.jsonl
              + data/count_v4/manifest_eval.jsonl（k/kind/slot map）
  - Fig1c/1d：results/A_diag_report.md（探针与粒度实测数字）
  - Fig2：results/bootstrap_ci.md（主表 CI）+ A_report 终态
  - Fig4：逐 (variant,k) 格子由 records 现算（每格 n=10）
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CD = Path(__file__).resolve().parents[1]
OUT = CD / "docs/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, LIGHT, GRAY, RED = "#1e3a8a", "#3b82f6", "#bfdbfe", "#64748b", "#b91c1c"
PALE = "#eff6ff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRAY, "axes.linewidth": 0.6,
    "axes.labelcolor": "#111827", "text.color": "#111827",
    "xtick.color": GRAY, "ytick.color": GRAY,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def style_ax(ax, ygrid=True):
    if ygrid:
        ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.35)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------- 数据 ----
MAN = {r["file"]: r for r in map(json.loads, open(CD / "data/count_v4/manifest_eval.jsonl"))}
ARMS = {  # 展示名 -> results/eval_count_v4/<dir>
    "Prior\n(dirty data)": "run11",
    "A-base\n(clean data)": "abase",
    "arm0\n(+loc)": "arm0",
    "arm1-head\n(+symbols)": "arm1_head",
    "arm2+head v2\n(deployed)": "arm2_headv2",
}


def arm_records(dirname):
    return [json.loads(l) for l in open(CD / f"results/eval_count_v4/{dirname}/records.jsonl")]


def slot_map(prompt):
    return {l: int(n) for l, n in re.findall(r"\(([A-E])\) (\d+) 次", prompt)}


CELLS = {}          # arm -> (kind,k) -> n_correct
PREDN_RUN11 = Counter()
for disp, dirname in ARMS.items():
    per = defaultdict(int); tot = Counter()
    for r in arm_records(dirname):
        m = MAN[r["file"]]
        cell = (m["kind"], m["k"])
        tot[cell] += 1
        per[cell] += int(r["pred"] == m["answer"])
        if dirname == "run11":
            sm = slot_map(m["prompt"])
            PREDN_RUN11[sm.get(r["pred"])] += 1
    assert all(tot[c] == 10 for c in tot), tot
    CELLS[disp] = {c: per[c] for c in tot}

print("逐格 n/10：")
for disp in ARMS:
    row = "  ".join(f"{k[0].replace('count_','')}-k{k[1]}:{CELLS[disp][k]}" for k in sorted(CELLS[disp]))
    print(f"  {disp!r}: {row}")
print(f"run11 pred_N 分布: {dict(sorted(PREDN_RUN11.items(), key=lambda x: (x[0] is None, x[0])))}")

CELL_KEYS = [("count_gap", 1), ("count_gap", 2), ("count_gap", 3),
             ("count_nogap", 1), ("count_nogap", 2), ("count_nogap", 3)]


# ---------------------------------------------------------------- Fig 1 ----
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8))

# (a) 边界重测
ax = axes[0][0]
names = ["7B prior\nckpt", "7B no-fast-\nflow", "30B\nzero-shot", "30B +\nexpert-LoRA"]
vals = [46.7, 48.3, 43.3, 33.3]
bars = ax.bar(range(4), vals, width=0.62, color=BLUE, edgecolor=NAVY, linewidth=0.6)
ax.axhline(33.3, color=GRAY, linestyle="--", linewidth=0.8)
ax.text(4.42, 29.6, "chance 33.3", color=GRAY, fontsize=6.5, ha="right")
ax.axhline(60.0, color=RED, linestyle=":", linewidth=0.9)
ax.text(4.42, 61.2, "constant-answer 60\n(old imbalanced eval)", color=RED, fontsize=6.5, ha="right")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=6.3)
ax.set_xlim(-0.6, 4.5)
ax.set_ylim(0, 78); ax.set_ylabel("v4 count accuracy (%)", fontsize=7.5)
ax.set_title("(a) The boundary, re-measured (n=60, balanced)", fontsize=8, loc="left")
style_ax(ax)

# (b) 误差结构（run11）
ax = axes[0][1]
gt = [20, 20, 20]
pred = [PREDN_RUN11[1], PREDN_RUN11[2], PREDN_RUN11[3]]
x = range(3); w = 0.36
ax.bar([i - w / 2 for i in x], gt, w, color=LIGHT, edgecolor=GRAY, linewidth=0.6, label="ground truth (uniform)")
bars = ax.bar([i + w / 2 for i in x], pred, w, color=BLUE, edgecolor=NAVY, linewidth=0.6, label="predicted N (run11)")
for b, v in zip(bars, pred):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(["N=1", "N=2", "N=3"])
ax.set_ylim(0, 50); ax.set_ylabel("# eval clips", fontsize=7.5)
ax.set_title("(b) Error structure: over-segmentation, never 3", fontsize=8, loc="left")
ax.legend(fontsize=6.3, frameon=False, loc="upper right")
style_ax(ax)

# (c) 探针+对照
ax = axes[1][0]
labels = ["P1 window\npresence", "P1 majority\nbaseline", "P2 global\ncount", "P2 duration-\nonly proxy", "P2 permut.\ncontrol"]
vals = [93.3, 74.0, 72.3, 67.0, 50.0]
cols = [BLUE, LIGHT, BLUE, LIGHT, LIGHT]
bars = ax.bar(range(5), vals, width=0.6, color=cols, edgecolor=NAVY, linewidth=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=6.3)
ax.set_ylim(0, 105); ax.set_ylabel("decoding accuracy (%)", fontsize=7.5)
ax.set_title("(c) Probes: presence readable, count ≈ duration proxy", fontsize=8, loc="left")
style_ax(ax)

# (d) 粒度
ax = axes[1][1]
xs = [0.5, 1.0, 2.0]; ys = [95, 91, 73]
ax.plot(xs, ys, "-o", color=BLUE, markersize=4, linewidth=1.2)
for xx, yy in zip(xs, ys):
    ax.annotate(f"{yy}%", (xx, yy), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax.axhline(100, color="none")
ax.axvspan(3.0, 4.6, color=PALE)
ax.text(3.8, 45, "deployed\n4 s virtual\nrows", ha="center", fontsize=6.5, color=NAVY)
ax.set_xlim(0.2, 4.6); ax.set_ylim(0, 105)
ax.set_xticks([0.5, 1, 2, 3, 4]); ax.set_xticklabels(["0.5", "1", "2", "3", "4"])
ax.set_xlabel("window size (s)", fontsize=7.5)
ax.set_ylabel("% multi-episode clips with a\nfully-absent window", fontsize=7)
ax.set_title("(d) Granularity: 0.4–0.7 s gaps need ≤1 s windows", fontsize=8, loc="left")
style_ax(ax)

fig.tight_layout(pad=0.6)
fig.savefig(OUT / "fig1_diagnosis.png", dpi=300)
plt.close(fig)
print("fig1 done")

# ---------------------------------------------------------------- Fig 2 ----
fig, ax = plt.subplots(figsize=(6.5, 3.1))
steps = [
    ("Prior ckpt\n(dirty data)", 46.7, None, None),
    ("A-base\nclean balanced", 51.7, 5.0, "clean data"),
    ("arm0\n+localization", 61.7, 10.0, "episode-localization\nsupervision"),
    ("arm1-head\n+symbol channel", 63.3, 1.7, "event-symbol\nside channel"),
    ("arm2+head v2\ndeployed", 65.0, 1.7, "edge-band\nhead v2"),
]
for i, (name, val, delta, _why) in enumerate(steps):
    base = steps[i - 1][1] if i else 0
    if i == 0:
        ax.bar(i, val, width=0.58, color=LIGHT, edgecolor=GRAY, linewidth=0.7)
        ax.text(i, val + 0.8, f"{val:.1f}", ha="center", fontsize=7.5)
    else:
        ax.bar(i, delta, bottom=base, width=0.58, color=BLUE, edgecolor=NAVY, linewidth=0.7)
        ax.plot([i - 1 + 0.29, i - 0.29], [base, base], color=GRAY, linewidth=0.6, linestyle=":")
        if delta < 4:   # 小段：标签放段右侧，避免顶到 ceiling 线
            ax.text(i + 0.36, base + delta / 2, f"+{delta:.1f}",
                    ha="left", va="center", fontsize=6.8)
        else:
            ax.text(i, base + delta + 0.8, f"+{delta:.1f}", ha="center", fontsize=7.5)
    ax.text(i, -6.5, name, ha="center", va="top", fontsize=6.6)
ax.axhline(66.7, color=RED, linestyle="--", linewidth=0.8)
ax.text(5.6, 68.0, "oracle ceiling 66.7 (arm2-oracle)", color=RED, fontsize=6.5, ha="right")
ax.axhline(33.3, color=GRAY, linestyle="--", linewidth=0.8)
ax.text(5.6, 34.2, "chance 33.3", color=GRAY, fontsize=6.5, ha="right")
ax.set_xlim(-0.6, 5.65); ax.set_ylim(0, 76)
ax.set_xticks([]); ax.set_ylabel("v4 count accuracy (%)", fontsize=7.5)
ax.set_title("Repair waterfall: 46.7 → 65.0 deployed (66.7 oracle)", fontsize=8.5, loc="left")
style_ax(ax)
fig.subplots_adjust(bottom=0.24)
fig.savefig(OUT / "fig2_waterfall.png", dpi=300)
plt.close(fig)
print("fig2 done")

# ---------------------------------------------------------------- Fig 3 ----
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 63); ax.axis("off")


def node(x, y, w, h, text, fc=PALE, ec=NAVY, fs=6.3, dashed=False, tc="#111827"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                               linewidth=0.9, linestyle="--" if dashed else "-", zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=3)


def arrow(x0, y0, x1, y1, dashed=False, color=NAVY):
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.9,
                                linestyle="--" if dashed else "-",
                                shrinkA=1, shrinkB=1, mutation_scale=8), zorder=1)


node(2, 36, 14, 13, "input video\n(real frames)")
node(20, 50, 22, 9, "vision tower (frozen) · real rows")
node(20, 26, 21, 11, "FastFlow connector (frozen\nVideoMAE) · virtual rows")
node(44, 26, 15, 11, "per-0.5 s window\nfeatures\n+[t−1,t,t+1]")
node(62, 20, 14, 12, "head v2:\nsix-band pooling\n→ # . |", fc=LIGHT)
node(78, 4, 17, 10, "timeline “###.|”\nin prompt (1 token/0.5 s)", fc=LIGHT, fs=5.9)
node(76, 36, 14, 15, "LLM decoder\n(Qwen2.5-Omni 7B,\ntop-4 layers tuned)", fc=LIGHT, fs=6.0)
node(92.5, 39, 6.5, 10, "count", fs=6.3, fc="#ffffff")
node(43.5, 53, 32, 9, "episode-localization supervision (training only)",
     dashed=True, fc="#ffffff", tc=GRAY, fs=5.7)

arrow(9, 49, 20, 54.5)                 # video -> vision tower
arrow(16, 39, 20, 32)                  # video -> connector
arrow(42, 51.5, 76, 44)                # real rows -> LLM
ax.text(56, 47.0, "real rows", fontsize=5.8, color=GRAY, ha="center")
arrow(41, 31.5, 44, 31.5)              # connector -> windows
arrow(59, 31.5, 62, 26.5)              # windows -> head
arrow(69, 20, 79.5, 14)                # head -> timeline
arrow(85, 14, 84, 36)                  # timeline -> LLM
arrow(90, 44, 92.5, 44)                # LLM -> count
arrow(66, 53, 78, 51, dashed=True, color=GRAY)     # loc supervision -> LLM
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig3_architecture.png", dpi=300)
plt.close(fig)
print("fig3 done")

# ---------------------------------------------------------------- Fig 4 ----
fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.4), sharey=True)
xt = list(range(5))
short = ["Prior", "A-base", "arm0", "arm1-head", "arm2\n+hv2"]
for j, cell in enumerate(CELL_KEYS):
    ax = axes[j // 3][j % 3]
    ys = [CELLS[a][cell] for a in ARMS]
    kind, k = cell
    ax.plot(xt, ys, "-o", color=BLUE, markersize=3.5, linewidth=1.1)
    ax.axhline(10 / 3, color=GRAY, linestyle="--", linewidth=0.7)
    if j == 0:
        ax.text(4.4, 3.0, "chance", fontsize=6, color=GRAY, ha="right")
    for xi, yi in zip(xt, ys):
        ax.annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=6.5)
    ax.set_title(f"{'gap' if kind=='count_gap' else 'nogap'} · k={k}", fontsize=7.5)
    ax.set_xticks(xt); ax.set_xticklabels(short, fontsize=5.8)
    ax.set_ylim(0, 10.8)
    style_ax(ax)
    if j % 3 == 0:
        ax.set_ylabel("correct (of 10)", fontsize=7)
fig.tight_layout(pad=0.6)
fig.savefig(OUT / "fig4_perk.png", dpi=300)
plt.close(fig)
print("fig4 done")
print("全部图已输出 →", OUT)
