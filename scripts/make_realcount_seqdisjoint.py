#!/usr/bin/env python3
"""Build a sequence-disjoint REALCOUNT training manifest.

The REALCOUNT evaluation clips come from 11 VOT-LT sequences. The 145-window
training manifest excludes evaluation *spans* but still shares 7 sequences with
the evaluation set. This script keeps only windows from sequences that never
appear in `manifest_eval.jsonl`, so a model trained on it has not seen any
frame from an evaluation sequence.

Usage:
    python3 scripts/make_realcount_seqdisjoint.py
Output:
    data/realcount_v1/manifest_train_seqdisjoint.jsonl
"""
import json
from collections import Counter
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
EVAL = CD / "data/realcount_v1/manifest_eval.jsonl"
TRAIN = CD / "data/realcount_v1/manifest_train_expanded_fixed.jsonl"
OUT = CD / "data/realcount_v1/manifest_train_seqdisjoint_fixed.jsonl"


def main():
    ev = [json.loads(line) for line in EVAL.read_text().splitlines() if line.strip()]
    tr = [json.loads(line) for line in TRAIN.read_text().splitlines() if line.strip()]
    ev_seqs = {r["seq"] for r in ev}
    keep = [r for r in tr if r["seq"] not in ev_seqs]
    dropped = [r for r in tr if r["seq"] in ev_seqs]

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n")
    print(f"eval sequences: {len(ev_seqs)} ({sorted(ev_seqs)})")
    print(f"train windows: {len(tr)} -> {len(keep)} kept, {len(dropped)} dropped")
    print(f"kept sequences: {len({r['seq'] for r in keep})}")
    print(f"kept k: {dict(sorted(Counter(r['k'] for r in keep).items()))}")
    print("->", OUT)


if __name__ == "__main__":
    main()
