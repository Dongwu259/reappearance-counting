#!/usr/bin/env python3
"""Compare clean-prompt retrain results against the v1 reference runs.

Read-only: this script never edits the paper, the checkpoints, or the results.
It produces a markdown diff table plus narrative triggers for the v2 update.

Usage:
    python3 scripts/compare_clean_results.py
    python3 scripts/compare_clean_results.py --strict   # exit 1 if a required run is missing

Output:
    docs/paper/V2_RESULT_DIFF.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
DEFAULT_OUT = CD / "docs/paper/V2_RESULT_DIFF.md"

MANIFESTS = {
    "rc": CD / "data/realcount_v1/manifest_eval.jsonl",
    "v4": CD / "data/count_v4/manifest_eval.jsonl",
}

# clean path -> v1 path. `v1=None` means the clean arm is new (no v1 counterpart).
COMPARISONS = [
    # REALCOUNT
    dict(name="RC 1ep oracle @GT", clean="results/eval_realcount/clean_oracle_e1_gt",
         v1="results/eval_realcount/oracle_fixed_e1_gt", manifest="rc", required=True),
    dict(name="RC 1ep oracle @head", clean="results/eval_realcount/clean_oracle_e1_head",
         v1="results/eval_realcount/oracle_fixed_e1_head", manifest="rc", required=False),
    dict(name="RC 1ep head reader @head", clean="results/eval_realcount/clean_head_e1_head",
         v1="results/eval_realcount/peft_lora_rsym_paired", manifest="rc", required=False),
    dict(name="RC 1ep head reader @GT", clean="results/eval_realcount/clean_head_e1_gt",
         v1="results/eval_realcount/peft_lora_rsym_paired_gteval", manifest="rc", required=False),
    dict(name="RC 3ep oracle full @GT", clean="results/eval_realcount/clean_oracle_e3_gt",
         v1="results/eval_realcount/oracle_fixed_e3_gt", manifest="rc", required=True),
    dict(name="RC 3ep seq-disjoint @GT", clean="results/eval_realcount/clean_seqdisj_e3_gt",
         v1="results/eval_realcount/seqdisj_fixed_e3_gt", manifest="rc", required=True),
    dict(name="RC 3ep seq-disjoint @head", clean="results/eval_realcount/clean_seqdisj_e3_head",
         v1="results/eval_realcount/seqdisj_fixed_e3_head", manifest="rc", required=True),
    dict(name="RC 3ep no-symbol", clean="results/eval_realcount/clean_nosym_e3_nosym",
         v1="results/eval_realcount/ctrl_nosym_e3_nosym", manifest="rc", required=True),
    dict(name="RC 3ep shuffled symbols", clean="results/eval_realcount/clean_shuf_e3_gt",
         v1="results/eval_realcount/ctrl_shuf_e3_gt", manifest="rc", required=True),
    dict(name="RC 2ep deployed head @head", clean="results/eval_realcount/clean_head_e2_head",
         v1="results/eval_realcount/p04_head_e2_final", manifest="rc", required=True),
    dict(name="RC 2ep deployed head @GT", clean="results/eval_realcount/clean_head_e2_gt",
         v1="results/eval_realcount/p04_head_e2_gteval", manifest="rc", required=True),
    # Synthetic retention (v4)
    dict(name="v4 1ep oracle", clean="results/eval_count_v4/clean_oracle_e1_gt",
         v1="results/eval_count_v4/oracle_fixed_e1_gt", manifest="v4", required=True),
    dict(name="v4 3ep oracle full", clean="results/eval_count_v4/clean_oracle_e3_gt",
         v1="results/eval_count_v4/oracle_fixed_e3_gt", manifest="v4", required=True),
    dict(name="v4 3ep seq-disjoint", clean="results/eval_count_v4/clean_seqdisj_e3_gt",
         v1="results/eval_count_v4/seqdisj_fixed_e3_gt", manifest="v4", required=True),
    dict(name="v4 3ep no-symbol", clean="results/eval_count_v4/clean_nosym_e3_nosym",
         v1="results/eval_count_v4/ctrl_nosym_e3_nosym", manifest="v4", required=True),
    dict(name="v4 3ep shuffled symbols", clean="results/eval_count_v4/clean_shuf_e3_gt",
         v1="results/eval_count_v4/ctrl_shuf_e3_gt", manifest="v4", required=False),
    dict(name="v4 2ep deployed head", clean="results/eval_count_v4/clean_head_e2_head",
         v1="results/eval_count_v4/p04_head_e2_final", manifest="v4", required=True),
]


def load_manifest(kind: str) -> dict[str, dict]:
    rows = [json.loads(line) for line in MANIFESTS[kind].read_text().splitlines() if line.strip()]
    return {row["file"]: row for row in rows}


def load_result(path: str | None) -> dict | None:
    if path is None:
        return None
    root = CD / path
    summary_path = root / "summary.json"
    records_path = root / "records.jsonl"
    if not summary_path.exists() or not records_path.exists():
        return None
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    if not records:
        return None
    return {
        "summary": json.loads(summary_path.read_text()),
        "records": records,
    }


def stats(result: dict | None, manifest: dict[str, dict]) -> dict | None:
    if result is None:
        return None
    records = result["records"]
    n = len(records)
    correct = sum(1 for r in records if r.get("pred") == r.get("gold"))
    parse_fail = sum(1 for r in records if r.get("pred") not in ("A", "B", "C"))
    by_k: dict[int | None, list[int]] = defaultdict(lambda: [0, 0])
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pred_dist = Counter(str(r.get("pred")) for r in records)
    for r in records:
        row = manifest.get(r["file"], {})
        k = row.get("k")
        kind = row.get("kind", "?")
        ok = int(r.get("pred") == r.get("gold"))
        by_k[k][0] += ok
        by_k[k][1] += 1
        by_kind[kind][0] += ok
        by_kind[kind][1] += 1
    return {
        "n": n,
        "correct": correct,
        "acc": correct / n,
        "parse_fail": parse_fail,
        "by_k": dict(by_k),
        "by_kind": dict(by_kind),
        "pred_dist": pred_dist,
    }


def fmt_cell(s: dict | None) -> str:
    if s is None:
        return "—"
    return f"{100 * s['acc']:.1f}% ({s['correct']}/{s['n']})"


def fmt_by_k(by_k: dict[int | None, list[int]]) -> str:
    parts = []
    for k in sorted(by_k, key=lambda x: (x is None, x)):
        ok, total = by_k[k]
        label = "k?" if k is None else f"k{k}"
        parts.append(f"{label} {ok}/{total}")
    return ", ".join(parts)


def fmt_by_kind(by_kind: dict[str, list[int]]) -> str:
    return ", ".join(f"{kind} {ok}/{total}" for kind, (ok, total) in sorted(by_kind.items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="exit 1 if a required clean run is missing")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    manifests = {kind: load_manifest(kind) for kind in MANIFESTS}
    rows = []
    pending_required = []
    pending_optional = []
    v1_missing = []

    for comp in COMPARISONS:
        v1 = stats(load_result(comp["v1"]), manifests[comp["manifest"]])
        clean = stats(load_result(comp["clean"]), manifests[comp["manifest"]])
        if v1 is None and clean is not None and comp["required"]:
            v1_missing.append(comp["name"])
        if clean is None:
            (pending_required if comp["required"] else pending_optional).append(comp["name"])
        delta_pp = None
        delta_clips = None
        if v1 is not None and clean is not None:
            delta_pp = 100 * (clean["acc"] - v1["acc"])
            delta_clips = clean["correct"] - v1["correct"]
        by = fmt_by_k(clean["by_k"]) if clean else ("pending" if comp["required"] else "optional")
        if comp["manifest"] == "v4" and clean:
            by = fmt_by_kind(clean["by_kind"])
        rows.append((comp, v1, clean, delta_pp, delta_clips, by))

    complete = sum(1 for _, v1, clean, *_ in rows if v1 is not None and clean is not None)
    lines = [
        "# V2 result diff — clean-prompt retrain vs v1",
        "",
        f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"**Status:** {complete}/{len(rows)} comparisons complete; "
        f"{len(pending_required)} required pending; {len(pending_optional)} optional pending; "
        f"{len(v1_missing)} v1 reference missing.",
        "",
        "Read-only output. Do not edit `main.tex` from this table directly; use the narrative",
        "triggers below, then update the tables and rerun `scripts/audit_paper_numbers.py`.",
        "",
        "## Summary",
        "",
        "| Comparison | v1 | clean | Δ pp | Δ clips | clean by-k / by-kind |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for comp, v1, clean, delta_pp, delta_clips, by in rows:
        dpp = "—" if delta_pp is None else f"{delta_pp:+.1f}"
        dcl = "—" if delta_clips is None else f"{delta_clips:+d}"
        lines.append(
            f"| {comp['name']} | {fmt_cell(v1)} | {fmt_cell(clean)} | {dpp} | {dcl} | {by} |"
        )

    lines += ["", "## Narrative triggers", ""]
    triggers = []

    def trigger(condition: bool, text: str) -> None:
        if condition:
            triggers.append(f"- [ ] {text}")

    def find(name: str):
        for comp, v1, clean, dpp, dcl, _ in rows:
            if comp["name"] == name:
                return v1, clean, dpp, dcl
        raise KeyError(name)

    v1, clean, dpp, dcl = find("RC 3ep seq-disjoint @GT")
    trigger(clean is not None and clean["acc"] < 0.8889,
            "seq-disjoint oracle dropped below 16/18; re-check the primary oracle claim before updating the abstract.")
    trigger(clean is not None and v1 is not None and abs(dcl) >= 1,
            "seq-disjoint oracle moved by at least 1 clip; update abstract, §7.1, Appendix C.")

    v1, clean, dpp, dcl = find("RC 3ep oracle full @GT")
    trigger(clean is not None and v1 is not None and abs(dcl) >= 1,
            "full-145 oracle moved by at least 1 clip; update the strict/leading-letter split.")

    v1, clean, dpp, dcl = find("RC 2ep deployed head @head")
    trigger(clean is not None and clean["acc"] < 0.5556,
            "deployed head fell to or below the unadapted reader (55.6%); the deployment claim needs rewriting.")
    trigger(clean is not None and v1 is not None and abs(dcl) >= 1,
            "deployed head moved by at least 1 clip; update §7.1 and the residual-gap sentence.")
    _, clean_shuf, _, _ = find("RC 3ep shuffled symbols")
    trigger(clean is not None and clean_shuf is not None and abs(clean["acc"] - clean_shuf["acc"]) <= 0.0556,
            "deployed head is within 1 clip of the shuffled control; the deployable-head claim is not supported.")
    trigger(clean is not None and clean["correct"] - 10 <= 1,
            "deployed head is only 1 clip above the unadapted reader (10/18); scope the deployment claim.")

    v1, clean, dpp, dcl = find("RC 3ep no-symbol")
    _, clean_shuf, _, _ = find("RC 3ep shuffled symbols")
    trigger(clean is not None and clean_shuf is not None and clean["acc"] >= clean_shuf["acc"],
            "no-symbol >= shuffled: the content-free control ordering flipped; the mechanism claim is at risk.")
    v1o, cleano, _, _ = find("RC 3ep oracle full @GT")
    trigger(clean is not None and cleano is not None and clean["acc"] >= cleano["acc"],
            "no-symbol >= full oracle: the repair claim is at risk; stop and inspect the runs before editing.")
    v1q, cleanq, _, _ = find("RC 3ep seq-disjoint @head")
    trigger(cleano is not None and cleanq is not None and cleanq["acc"] >= cleano["acc"],
            "seq-disjoint @head >= seq-disjoint @GT: the detector-mismatch claim is at risk.")

    for name in ["v4 1ep oracle", "v4 3ep oracle full", "v4 3ep seq-disjoint", "v4 2ep deployed head"]:
        v1, clean, dpp, dcl = find(name)
        trigger(clean is not None and dpp is not None and dpp <= -5.0,
                f"{name}: synthetic retention dropped by >=5pp; check whether the clean prompts changed general behavior.")

    # Point-estimate moves in the 1-epoch table (the paper currently prints 50.0/68.3).
    v1, clean, dpp, dcl = find("RC 1ep oracle @GT")
    trigger(clean is not None and v1 is not None and abs(dcl) >= 1,
            "1-epoch oracle moved; update §7.1 ('1 epoch reaches 50.0') and the Table 6 row.")
    v1, clean, dpp, dcl = find("v4 1ep oracle")
    trigger(clean is not None and v1 is not None and abs(dcl) >= 1,
            "v4 1-epoch retention moved; update the Table 6/Appendix C 68.3 value.")

    for comp, v1, clean, dpp, dcl, _ in rows:
        if clean is not None and clean["parse_fail"] > 0:
            triggers.append(f"- [ ] {comp['name']}: {clean['parse_fail']} parse failure(s); inspect `records.jsonl`.")

    if not triggers:
        triggers.append(
            "- [ ] No narrative alert fired. The summary may still contain point-estimate moves; "
            "update any table row whose Δ clips is nonzero."
        )
    lines += triggers

    lines += ["", "## Pending clean runs", ""]
    if pending_required:
        lines += [f"- Required: `{name}`" for name in pending_required]
    if pending_optional:
        lines += [f"- Optional: `{name}`" for name in pending_optional]
    if not pending_required and not pending_optional:
        lines.append("- None.")
    if v1_missing:
        lines += ["", "## v1 reference missing", ""]
        lines += [f"- `{name}`" for name in v1_missing]

    lines += [
        "",
        "## Update procedure",
        "",
        "1. Re-run this script after each clean eval finishes; use `--strict` when all required runs exist.",
        "2. Read the narrative triggers first; if a control ordering flipped, inspect the records before editing.",
        "3. Update Tables 5--6, §7.1, Appendix C, abstract point estimates; do not change mechanism sentences",
        "   unless a control ordering actually flipped.",
        "4. Close Appendix A item 5 (class-name mismatch) only after the corrected-prompt numbers are in.",
        "5. Update `scripts/audit_paper_numbers.py` expected values, rerun it, rebuild package/PDF/zip, upload v2.",
        "",
    ]

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({complete}/{len(rows)} complete; "
          f"{len(pending_required)} required pending)")

    if args.strict and (pending_required or v1_missing):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
