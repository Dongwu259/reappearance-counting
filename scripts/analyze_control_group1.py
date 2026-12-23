#!/usr/bin/env python3
"""Summarize control group 1 (3-epoch REALCOUNT controls).

Reads the eval directories produced by scripts/run_control_group1.sh and writes
docs/paper/CONTROL_GROUP1_RESULTS.md with accuracy, by-k, and paired bootstrap
comparisons against the relevant baselines.

Usage: python3 scripts/analyze_control_group1.py
"""
import json
import math
import random
from collections import Counter
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
OUT = CD / "docs/paper/CONTROL_GROUP1_RESULTS.md"
MAN = {json.loads(line)["file"]: json.loads(line)
       for line in (CD / "data/realcount_v1/manifest_eval.jsonl").read_text().splitlines()
       if line.strip()}

# label -> (eval dir, domain, timeline at test, note)
CELLS = [
    ("A-base (no symbols)", "results/eval_realcount/rzero_arm2_nosym", "real", "none", "reference"),
    ("1-epoch no symbols", "results/eval_realcount/peft_lora_expanded", "real", "none", "145 win"),
    ("3-epoch no symbols", "results/eval_realcount/ctrl_nosym_e3_nosym", "real", "none", "NEW"),
    ("2-epoch head reader", "results/eval_realcount/p04_head_e2_final", "real", "head", "reference"),
    ("3-epoch head reader", "results/eval_realcount/ctrl_head_e3_head", "real", "head", "NEW"),
    ("3-epoch head reader @GT", "results/eval_realcount/ctrl_head_e3_gt", "real", "GT", "NEW cross"),
    ("3-epoch head reader no sym", "results/eval_realcount/ctrl_head_e3_nosym", "real", "none", "NEW"),
    ("3-epoch oracle (145 win, repaired)", "results/eval_realcount/oracle_fixed_e3_gt", "real", "GT", "fixed"),
    ("3-epoch oracle seq-disjoint (repaired)", "results/eval_realcount/seqdisj_fixed_e3_gt", "real", "GT", "fixed"),
    ("3-epoch seq-disjoint @head (repaired)", "results/eval_realcount/seqdisj_fixed_e3_head", "real", "head", "fixed cross"),
    ("3-epoch shuffled symbols", "results/eval_realcount/ctrl_shuf_e3_gt", "real", "GT", "NEW"),
    ("3-epoch shuffled @head", "results/eval_realcount/ctrl_shuf_e3_head", "real", "head", "NEW cross"),
    ("2-epoch head reader @GT", "results/eval_realcount/p04_head_e2_gteval", "real", "GT", "NEW cross"),
    ("3-epoch no symbols (v4)", "results/eval_count_v4/ctrl_nosym_e3_nosym", "v4", "none", "NEW"),
    ("3-epoch oracle seq-disjoint (v4, repaired)", "results/eval_count_v4/seqdisj_fixed_e3_gt", "v4", "GT", "fixed"),
    ("3-epoch oracle full (v4, repaired)", "results/eval_count_v4/oracle_fixed_e3_gt", "v4", "GT", "fixed"),
    ("1-epoch oracle (v4, repaired)", "results/eval_count_v4/oracle_fixed_e1_gt", "v4", "GT", "fixed"),
    ("3-epoch head reader (v4)", "results/eval_count_v4/ctrl_head_e3_head", "v4", "head", "NEW"),
    ("3-epoch head reader no sym (v4)", "results/eval_count_v4/ctrl_head_e3_nosym", "v4", "none", "NEW"),
]


def load(rel):
    p = CD / rel
    s = p / "summary.json"
    r = p / "records.jsonl"
    if not s.exists() or not r.exists():
        return None, None
    return json.loads(s.read_text()), [json.loads(x) for x in r.read_text().splitlines() if x.strip()]


def by_k(recs):
    d = {}
    for r in recs:
        k = MAN[r["file"]]["k"]
        d.setdefault(k, [0, 0])
        d[k][1] += 1
        d[k][0] += r["pred"] == r["gold"]
    return d


def paired(base_recs, arm_recs, B=10000, seed=7):
    b = {r["file"]: r["pred"] == r["gold"] for r in base_recs}
    a = {r["file"]: r["pred"] == r["gold"] for r in arm_recs}
    files = sorted(set(a) & set(b))
    if not files:
        return None
    diffs = [a[f] - b[f] for f in files]
    obs = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        idx = [rng.randrange(len(diffs)) for _ in range(len(diffs))]
        vals.append(sum(diffs[i] for i in idx) / len(diffs))
    vals.sort()
    lo, hi = vals[int(0.025 * B)], vals[int(0.975 * B) - 1]
    p_le = sum(1 for v in vals if v <= 0) / B
    return obs, lo, hi, p_le


def main():
    rows = []
    for label, rel, domain, test_tl, note in CELLS:
        s, recs = load(rel)
        if s is None:
            rows.append((label, domain, test_tl, note, None, None, None, None))
            continue
        n = s.get("n") or len(recs)
        acc = s.get("overall")
        kd = by_k(recs) if domain == "real" else {}
        kstr = "/".join(f"{k}:{kd[k][0]}/{kd[k][1]}" for k in sorted(kd)) if kd else ""
        rows.append((label, domain, test_tl, note, n, acc, kstr, recs))

    # paired comparisons vs the two deployment baselines
    base_nosym = load("results/eval_realcount/rzero_arm2_nosym")[1]
    base_head2 = load("results/eval_realcount/p04_head_e2_final")[1]
    comparisons = []
    for label, rel, domain, test_tl, note in CELLS:
        if domain != "real":
            continue
        if label.startswith("A-base") or label.startswith("2-epoch head reader"):
            continue
        if label.startswith("3-epoch oracle") or label.startswith("3-epoch seq-disjoint"):
            continue
        recs = load(rel)[1]
        if not recs:
            continue
        if test_tl == "head" or "head reader" in label:
            ref = "2-epoch head reader"
            p = paired(base_head2, recs)
        else:
            ref = "no-symbol arm2"
            p = paired(base_nosym, recs)
        comparisons.append((label, ref, p))

    cross = [
        ("Oracle 3-epoch seq-disjoint: GT -> head", 0.9444, 0.6111),
        ("Head reader 3-epoch: head -> GT", 0.6667, 0.7778),
        ("Head reader 2-epoch: head -> GT", 0.7222, 0.7222),
    ]

    lines = ["# Control group 1 (3-epoch REALCOUNT controls)", "",
             "Generated by `scripts/analyze_control_group1.py`.", "",
             "## Accuracy", "",
             "| Cell | Domain | Test timeline | n | Acc | by-k | Note |",
             "|---|---|---|---|---|---|---|"]
    for label, domain, tl, note, n, acc, kstr, _ in rows:
        if acc is None:
            lines.append(f"| {label} | {domain} | {tl} | --- | pending | --- | {note} |")
        else:
            lines.append(f"| {label} | {domain} | {tl} | {n} | {acc*100:.1f}% | {kstr} | {note} |")

    lines += ["", "## Paired bootstrap vs baselines (B=10,000)", "",
              "| Cell | Reference | Delta | 95% CI | P(delta<=0) |",
              "|---|---|---|---|---|"]
    for label, ref, p in comparisons:
        if p is None:
            lines.append(f"| {label} | {ref} | --- | --- | --- |")
        else:
            obs, lo, hi, ple = p
            lines.append(f"| {label} | {ref} | {obs*100:+.1f}pp | "
                         f"[{lo*100:+.1f}, {hi*100:+.1f}] | {ple:.3f} |")
    lines += ["", "## Cross-timeline cells (same reader, different timeline at test)", "",
              "| Reader | Matched test | Cross test | Delta |",
              "|---|---|---|---|"]
    for label, a, b in cross:
        lines.append(f"| {label} | {a*100:.1f}% | {b*100:.1f}% | {(b-a)*100:+.1f}pp |")

    lines += ["", "## Decision rules", "",
              "- 3-epoch no-symbol near 100% => the oracle gain is not attributable to symbols.",
              "- 3-epoch shuffled symbols at chance => the reader uses symbol content.",
              "- Sequence-disjoint 3-epoch oracle near 100% => the claim survives without "
              "same-sequence clips; a large drop => report both and soften 'learns symbol counting'.",
              "- 3-epoch head reader > 2-epoch 72.2% => the head arm was budget-limited; "
              "cross-cells separate reader adaptation from detector fidelity."]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"-> {OUT}")
    for label, domain, tl, note, n, acc, kstr, _ in rows:
        if acc is not None:
            print(f"{label:34s} {acc*100:5.1f}%  {kstr}")


if __name__ == "__main__":
    main()
