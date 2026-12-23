#!/usr/bin/env python3
"""Parser-vs-reader baseline table from the existing arbitration artifact.

The arbitration run (scripts/parser_llm_arbitration.py) already evaluated a
deterministic '#'-run parser and a reader on the same 18 REALCOUNT clips under
21 timeline conditions. This script does not re-run either model; it extracts
the per-clip calls and reports the paired comparison the paper needs:

  * parser accuracy, reader accuracy,
  * parser-only / reader-only correct (the McNemar discordant cells),
  * exact two-sided McNemar p.

Conditions are grouped as: clean (gt, head), corrupted (flip/drop/jitter),
and structural (all-present, no-transitions).

Outputs
  results/eval_realcount/parser_baseline.json
  stdout: markdown table

Usage
  python3 scripts/make_parser_baseline_table.py
"""
import json
from pathlib import Path

from scipy.stats import binomtest

CD = Path(__file__).resolve().parents[1]
SRC = CD / "results/eval_realcount/probes/parser_gate.json"
OUT = CD / "results/eval_realcount/parser_baseline.json"


def summarize(pc):
    n = len(pc)
    p = sum(1 for r in pc if r["parser"] == r["k"])
    l = sum(1 for r in pc if r["llm"] == r["k"])
    p_only = sum(1 for r in pc if r["parser"] == r["k"] and r["llm"] != r["k"])
    l_only = sum(1 for r in pc if r["parser"] != r["k"] and r["llm"] == r["k"])
    mcn = 1.0
    if p_only + l_only:
        mcn = float(binomtest(p_only, p_only + l_only, 0.5).pvalue)
    return {"n": n, "parser_correct": p, "reader_correct": l,
            "parser_acc": round(p / n, 4), "reader_acc": round(l / n, 4),
            "parser_only": p_only, "reader_only": l_only,
            "mcnemar_p": round(mcn, 4)}


def group(name):
    if name == "gt":
        return "clean"
    if name == "head":
        return "deployed"
    if name.startswith("gt_flip") or name.startswith("gt_drop") or name.startswith("gt_jitter"):
        return "corrupted"
    if name in ("gt_all_present", "gt_no_transitions"):
        return "structural"
    if name.startswith("head_patch") or name == "head_gt_transitions":
        return "head repair"
    return "other"


def main():
    d = json.loads(SRC.read_text())
    report = {"source": str(SRC), "clips": 18, "conditions": {}}
    rows = []
    for split in ("seq", "deployed"):
        for cond, block in d["eval"][split].items():
            pc = block.get("per_clip")
            if not pc:
                continue
            s = summarize(pc)
            s["group"] = group(cond)
            report["conditions"][f"{split}/{cond}"] = s
            rows.append((split, cond, s))

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False))

    print("| split | condition | parser | reader | parser-only | reader-only | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for split, cond, s in rows:
        print(f"| {split} | {cond} | {s['parser_correct']}/{s['n']} | "
              f"{s['reader_correct']}/{s['n']} | {s['parser_only']} | "
              f"{s['reader_only']} | {s['mcnemar_p']:.3f} |")
    print("\n->", OUT)


if __name__ == "__main__":
    main()
