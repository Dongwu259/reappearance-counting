#!/usr/bin/env python3
"""Re-derive every table number in the paper from the archived records.

Dependency-free: this script only needs Python 3.8+ and the JSON files that ship
with the package. It does not load models, videos, or checkpoints.

Usage:
    python3 verify_results.py            # checks everything, writes verify_report.md
    python3 verify_results.py --quiet    # summary line only

Exit code is 0 only if every check passes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = []


def summary(rel):
    p = ROOT / rel / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def records(rel):
    p = ROOT / rel / "records.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def check(name, got, want, tol=5e-4):
    ok = got is not None and abs(float(got) - float(want)) <= tol
    rows.append((name, want, got, "PASS" if ok else "FAIL"))
    return ok


def check_eq(name, got, want):
    ok = got == want
    rows.append((name, want, got, "PASS" if ok else "FAIL"))
    return ok


def acc(recs):
    return sum(1 for r in recs if r["pred"] == r["gold"]) / max(1, len(recs))


# ---------------------------------------------------------------- Table 1
check("T1 prior checkpoint (run11)", summary("results/eval_count_v4/run11")["overall"], 0.4667)
check("T1 no-fast-flow retrain (t1)", summary("results/eval_count_v4/t1")["overall"], 0.4833)
check("T1 30B zero-shot", summary("results/eval_count_v4/base30b_plain")["overall"], 0.4333)
check("T1 30B expert-LoRA", summary("results/eval_count_v4/e2c_plain")["overall"], 0.3333)

# ---------------------------------------------------------------- Table 2
check("T2 A-base", summary("results/eval_count_v4/abase")["overall"], 0.5167)
check("T2 arm0 (+localization)", summary("results/eval_count_v4/arm0")["overall"], 0.6167)
check("T2 arm1 (+symbols, head v1)", summary("results/eval_count_v4/arm1_head")["overall"], 0.6333)
check("T2 arm2 oracle timelines", summary("results/eval_count_v4/arm2_oracle")["overall"], 0.6667)
check("T2 arm2 deployed head v2", summary("results/eval_count_v4/arm2_headv2")["overall"], 0.6500)

# text-only controls cited in Sec. 5
check("arm1 symbols withheld", summary("results/eval_count_v4/arm1_nosym")["overall"], 0.5500)
check("arm1 oracle timelines", summary("results/eval_count_v4/arm1_oracle")["overall"], 0.6167)
check("arm3 head == oracle (head)", summary("results/eval_count_v4/arm3_head")["overall"], 0.6000)
check("arm3 head == oracle (oracle)", summary("results/eval_count_v4/arm3_oracle")["overall"], 0.6000)
check("prior + unseen symbols", summary("results/eval_count_v4/run11_symbolsgt_zeroshot")["overall"], 0.4500)

# ---------------------------------------------------------------- Transfer (v1x)
check("v1x prior (run11)", summary("results/eval_count_v1x/unfz_run11")["overall"], 0.6111)
check("v1x A-base", summary("results/eval_count_v1x/abase_run")["overall"], 0.7667)
check("v1x arm1", summary("results/eval_count_v1x/arm1_run")["overall"], 0.7111)
check("v1x arm2", summary("results/eval_count_v1x/arm2_run")["overall"], 0.7222)
check("v1x arm3", summary("results/eval_count_v1x/arm3_run")["overall"], 0.7111)

# ---------------------------------------------------------------- Table 3 (REALCOUNT)
check("T3 run11 reader", summary("results/eval_realcount/rzero_run11")["overall"], 0.5000)
check("T3 arm2 no symbols", summary("results/eval_realcount/rzero_arm2_nosym")["overall"], 0.5556)
check("T3 arm2 + oracle timelines (cap50)", summary("results/eval_realcount/rsym_oracle_arm2_cap50")["overall"], 0.5000)
check("T3 arm2 + head timelines (v2, cap50)", summary("results/eval_realcount/rsym_deploy_arm2_realv2cap50")["overall"], 0.4444)
check("T3 30B zero-shot", summary("results/eval_realcount/rzero_30b")["overall"], 0.4444)

# probes and detector metadata
probes = json.loads((ROOT / "results/eval_realcount/probes/probes.json").read_text())
check("R-probe P1 slot presence", probes["P1_window_presence"]["acc_cv"], 0.7279, 1e-3)
check("R-probe P1 majority", probes["P1_window_presence"]["majority_baseline"], 0.7136, 1e-3)
check("R-probe P2 global count", probes["P2_global_count"]["acc_cv"], 0.3333, 1e-3)
check("R-probe P2 duration-only", probes["P2_global_count"]["duration_only_baseline"], 0.3333, 1e-3)
heads = json.loads((ROOT / "results/eval_realcount/probes/head_meta.json").read_text())
check("R detector v1 slot (Table 3)", heads["real_v1"]["slot_acc"], 0.5801, 1e-3)
check("R detector v2 slot (deployed)", heads["real_v2"]["slot_acc"], 0.6141, 1e-3)
check("Synthetic head v2 slot (64.7->81.6)", heads["synthetic_v2"]["slot_acc"], 0.8163, 1e-3)

# ---------------------------------------------------------------- Table 4 (adaptation bench)
check("T4 arm2 REALCOUNT", summary("results/eval_realcount/rzero_arm2_nosym")["overall"], 0.5556)
check("T4 arm2 v4", summary("results/eval_count_v4/arm2_nosym")["overall"], 0.5333)
check("T4 LoRA+replay REALCOUNT", summary("results/eval_realcount/peft_lora_replay")["overall"], 0.2778)
check("T4 LoRA+replay v4", summary("results/eval_count_v4/peft_lora_replay")["overall"], 0.5667)
check("T4 LoRA no replay REALCOUNT", summary("results/eval_realcount/peft_lora_noreplay")["overall"], 0.5000)
check("T4 LoRA no replay v4", summary("results/eval_count_v4/peft_lora_noreplay")["overall"], 0.5167)
check("T4 LoRA 145 REALCOUNT", summary("results/eval_realcount/peft_lora_expanded")["overall"], 0.5000)
check("T4 LoRA 145 v4", summary("results/eval_count_v4/peft_lora_expanded")["overall"], 0.5833)
check("T4 connector REALCOUNT", summary("results/eval_realcount/conn_real145")["overall"], 0.4444)
check("T4 connector v4", summary("results/eval_count_v4/conn_real145")["overall"], 0.5000)
check("T4 localization REALCOUNT", summary("results/eval_realcount/loc_real143")["overall"], 0.4444)
check("T4 localization v4", summary("results/eval_count_v4/loc_real143")["overall"], 0.6167)
check("T4 encoder REALCOUNT", summary("results/eval_realcount/vm2_real145")["overall"], 0.4444)
check("T4 encoder v4", summary("results/eval_count_v4/vm2_real145")["overall"], 0.5167)

# localization metrics
loc = summary("results/eval_count_v4/arm0_loc")
check("arm0 loc recall@IoU.5", loc["recall"], 0.844, 1e-3)
check("arm0 loc precision@IoU.5", loc["precision"], 0.697, 1e-3)
loc_r = summary("results/eval_realcount/loc_real143_loc")
check("loc-real boundary recall", loc_r["recall_iou50"], 0.189, 1e-3)
check("loc-real k match", loc_r["k_match"], 0.556, 1e-3)

# ---------------------------------------------------------------- Table 5 (paired symbol training)
check("T5 zero-shot, head test", summary("results/eval_realcount/rsym_deploy_arm2_realv2cap50")["overall"], 0.4444)
check("T5 zero-shot, GT test", summary("results/eval_realcount/rsym_oracle_arm2_cap50")["overall"], 0.5000)
check("T5 head-trained @ head", summary("results/eval_realcount/clean_head_e1_head")["overall"], 0.5000)
check("T5 head-trained @ GT", summary("results/eval_realcount/clean_head_e1_gt")["overall"], 0.6111)
check("T5 GT-trained @ GT", summary("results/eval_realcount/clean_oracle_e1_gt")["overall"], 0.4444)
check("T5 GT-trained @ head", summary("results/eval_realcount/clean_oracle_e1_head")["overall"], 0.4444)
check("T5 no symbols (head ckpt)", summary("results/eval_realcount/peft_lora_rsym_paired_nosym")["overall"], 0.5000)
check("T5 v4 head-trained no symbols", summary("results/eval_count_v4/peft_lora_rsym_paired_nosym")["overall"], 0.6333)
check("T5 v4 GT-trained no symbols", summary("results/eval_count_v4/peft_lora_rsym_oracle_nosym")["overall"], 0.6000)
check("T5 v4 head-trained @ head", summary("results/eval_count_v4/peft_lora_rsym_paired")["overall"], 0.6500)
check("T5 v4 head-trained @ GT", summary("results/eval_count_v4/peft_lora_rsym_paired_gteval")["overall"], 0.6667)
check("T5 v4 clean 1-epoch oracle @ GT", summary("results/eval_count_v4/clean_oracle_e1_gt")["overall"], 0.6500)
check("T5 v4 GT-trained @ head", summary("results/eval_count_v4/peft_lora_rsym_oracle_headeval")["overall"], 0.5833)

_o = {r["file"]: r["pred"] for r in records("results/eval_realcount/clean_oracle_e1_gt")}
_h = {r["file"]: r["pred"] for r in records("results/eval_realcount/clean_oracle_e1_head")}
check_eq("T5 timeline invariance (GT-trained)", sum(1 for f in _o if _o[f] == _h.get(f)), 18)

# ---------------------------------------------------------------- Table 6 (corrected-prompt controls, tab:curve)
# The v1 T6 block checked pre-correction p04_* results; the paper's Table 6 now
# uses the corrected-prompt clean_* runs. v1 results remain in results/ for the
# archive but are not used by Table 6. All new checks recompute from per-sample
# records and compare the summary as well.

def rec_acc(rel, variant=None):
    rs = records(rel)
    if variant is not None:
        rs = [r for r in rs if r.get("variant") == variant]
    return sum(1 for r in rs if r["pred"] == r["gold"]), len(rs)


def check_rec_acc(name, rel, want, n_expect, variant=None):
    got, n = rec_acc(rel, variant)
    check_eq(name + " (records)", f"{got}/{n}", f"{want}/{n_expect}")
    s = summary(rel)
    if s is not None and "overall" in s:
        check(name + " (summary)", s["overall"], want / n_expect, 5e-4)


t6 = [
    ("T6 1-epoch oracle corrected", "results/eval_realcount/clean_oracle_e1_gt", 8,
     "results/eval_count_v4/clean_oracle_e1_gt", 39),
    ("T6 3-epoch oracle full-145", "results/eval_realcount/clean_oracle_e3_gt", 18,
     "results/eval_count_v4/clean_oracle_e3_gt", 44),
    ("T6 3-epoch oracle seq-disjoint", "results/eval_realcount/clean_seqdisj_e3_gt", 17,
     "results/eval_count_v4/clean_seqdisj_e3_gt", 51),
    ("T6 3-epoch no symbols", "results/eval_realcount/clean_nosym_e3_nosym", 9,
     "results/eval_count_v4/clean_nosym_e3_nosym", 37),
    ("T6 3-epoch random-symbol train", "results/eval_realcount/clean_shuf_e3_gt", 11,
     "results/eval_count_v4/clean_shuf_e3_gt", 35),
    ("T6 2-epoch deployed head @head", "results/eval_realcount/clean_head_e2_head", 11,
     "results/eval_count_v4/clean_head_e2_head", 32),
]
for name, rc, rw, v4, vw in t6:
    check_rec_acc(name, rc, rw, 18)
    check_rec_acc(name + " v4", v4, vw, 60)
check_rec_acc("T6 2-epoch deployed head @GT", "results/eval_realcount/clean_head_e2_gt", 14, 18)
check_rec_acc("T6 3-epoch seq-disjoint @head", "results/eval_realcount/clean_seqdisj_e3_head", 12, 18)
# Legacy pre-correction pair still cited in Appendix D prose.
check("legacy pre-clean deployed pair (Appendix D prose)",
      summary("results/eval_realcount/p04_head_e2_final")["overall"], 0.7222)

# ---------------------------------------------------------------- Table 7 (seed variance, tab:seedvar)
seeds = [
    ("T7 deployed head @head s42", "results/eval_realcount/clean_head_e2_head", 11, 18),
    ("T7 deployed head @head s43", "results/eval_realcount/seed_head_e2_s43_head", 11, 18),
    ("T7 deployed head @head s44", "results/eval_realcount/seed_head_e2_s44_head", 11, 18),
    ("T7 deployed head @GT s42", "results/eval_realcount/clean_head_e2_gt", 14, 18),
    ("T7 deployed head @GT s43", "results/eval_realcount/seed_head_e2_s43_gt", 13, 18),
    ("T7 deployed head @GT s44", "results/eval_realcount/seed_head_e2_s44_gt", 16, 18),
    ("T7 random-symbol @GT s42", "results/eval_realcount/clean_shuf_e3_gt", 11, 18),
    ("T7 random-symbol @GT s43", "results/eval_realcount/seed_shuf_e3_s43_gt", 12, 18),
    ("T7 full oracle @GT s42", "results/eval_realcount/clean_oracle_e3_gt", 18, 18),
    ("T7 full oracle @GT s43", "results/eval_realcount/seed_oracle_e3_s43_gt", 18, 18),
    ("T7 seq oracle @GT s42", "results/eval_realcount/clean_seqdisj_e3_gt", 17, 18),
    ("T7 seq oracle @GT s43", "results/eval_realcount/seed_seqdisj_e3_s43_gt", 17, 18),
    ("T7 v4 full oracle s42", "results/eval_count_v4/clean_oracle_e3_gt", 44, 60),
    ("T7 v4 full oracle s43", "results/eval_count_v4/seed_oracle_e3_s43_gt", 51, 60),
    ("T7 v4 seq oracle s42", "results/eval_count_v4/clean_seqdisj_e3_gt", 51, 60),
    ("T7 v4 seq oracle s43", "results/eval_count_v4/seed_seqdisj_e3_s43_gt", 45, 60),
    ("T7 v4 deployed head s42", "results/eval_count_v4/clean_head_e2_head", 32, 60),
    ("T7 v4 deployed head s43", "results/eval_count_v4/seed_head_e2_s43_head", 36, 60),
    ("T7 v4 deployed head s44", "results/eval_count_v4/seed_head_e2_s44_head", 30, 60),
    ("T7 v4 random-symbol s42", "results/eval_count_v4/clean_shuf_e3_gt", 35, 60),
    ("T7 v4 random-symbol s43", "results/eval_count_v4/seed_shuf_e3_s43_gt", 38, 60),
]
for name, rel, want, n in seeds:
    check_rec_acc(name, rel, want, n)

# ---------------------------------------------------------------- Table 8 (timeline corruption / parser, tab:timeline)
import re as _re
tr = records("results/eval_timeline_curve/seqdisj_reader")
byvar = {}
for r in tr:
    byvar.setdefault(r["variant"], []).append(r)


def variant_counts(v):
    rs = byvar.get(v, [])
    reader = sum(1 for r in rs if r["pred"] == r["gold"])
    raw = sum(1 for r in rs if len(_re.findall(r"#+", r["timeline"])) == r["k"])
    clamped = sum(1 for r in rs if max(1, min(3, len(_re.findall(r"#+", r["timeline"])))) == r["k"])
    return reader, raw, clamped, len(rs)


for v, (rd, raw, cl) in {
    "gt": (17, 18, 18),
    "gt_all_present": (11, 0, 6),
    "gt_no_transitions": (14, 13, 13),
    "head": (12, 9, 11),
    "head_patch_absences": (14, 11, 13),
    "head_patch_boundaries": (12, 7, 11),
    "head_patch_both": (17, 14, 16),
    "gt_flip_10": (12, 6, 10),
}.items():
    got = variant_counts(v)
    check_eq(f"T8 {v} reader", f"{got[0]}/{got[3]}", f"{rd}/18")
    check_eq(f"T8 {v} parser raw", f"{got[1]}/{got[3]}", f"{raw}/18")
    check_eq(f"T8 {v} parser clamped", f"{got[2]}/{got[3]}", f"{cl}/18")
check_eq("T8 number of corruption variants", len(byvar), 21)

# ---------------------------------------------------------------- Table 9 (LaSOT pilot, tab:lasot)
ls_specs = [
    ("T9 GT", "results/eval_realcount2_lasot/gt_seqdisj", "gt", 12, 1.0),
    ("T9 head", "results/eval_realcount2_lasot/head_seqdisj", "head", 10, 0.3268625),
    ("T9 +abs", "results/eval_realcount2_lasot/curve_seqdisj", "head_patch_absences", 9, 1.0),
    ("T9 +both", "results/eval_realcount2_lasot/curve_seqdisj", "head_patch_both", 11, 1.0),
]
for name, rel, v, want, abs_want in ls_specs:
    rs = [r for r in records(rel) if r.get("variant") == v]
    got = sum(1 for r in rs if r["pred"] == r["gold"])
    check_eq(name + " (records)", f"{got}/{len(rs)}", f"{want}/16")
    ar = sum(r.get("absent_recall", 0.0) for r in rs) / max(1, len(rs))
    check(name + " absent recall", ar, abs_want, 5e-4)

# ---------------------------------------------------------------- Cross-VLM check (Appendix, Qwen2.5-VL)
cv = {}
for key in ("none", "gt_synthetic_note", "gt_generic_note", "shuffled"):
    cv[key] = json.loads((ROOT / "results/p1_cross_vlm" / f"qwen25vl_{key}.json").read_text())
for key, want in (("none", 6), ("gt_synthetic_note", 6), ("gt_generic_note", 7), ("shuffled", 7)):
    got = sum(1 for r in cv[key] if r["correct"])
    check_eq(f"Cross-VLM {key} correct", f"{got}/{len(cv[key])}", f"{want}/18")
check_eq("Cross-VLM none==gt preds", sum(1 for a, b in zip(cv["none"], cv["gt_synthetic_note"]) if a["pred"] == b["pred"]), 18)
check_eq("Cross-VLM none==generic preds", sum(1 for a, b in zip(cv["none"], cv["gt_generic_note"]) if a["pred"] == b["pred"]), 17)

# ---------------------------------------------------------------- Test-time timeline permutation (Appendix C)
perm_root = "results/eval_timeline_curve/permutation"
pr = records(perm_root + "/reader_deployed")
pn = records(perm_root + "/reader_deployed_none")
pby = {}
for r in pr:
    pby.setdefault(r["variant"], {})[r["file"]] = r
pnone = {r["file"]: r for r in pn}
pfiles = sorted(pby["ori"])
for v, want in (("ori", 11), ("gt", 14), ("gt_perm", 9),
                ("perm_s1", 11), ("perm_s2", 11), ("perm_s3", 10)):
    c = sum(1 for f in pfiles if pby[v][f]["pred"] == pby[v][f]["gold"])
    check_eq(f"Perm {v}", f"{c}/{len(pfiles)}", f"{want}/18")
cn = sum(1 for f in pfiles if pnone[f]["pred"] == pnone[f]["gold"])
check_eq("Perm none", f"{cn}/{len(pfiles)}", "7/18")
mean_perm = sum(sum(1 for v in ("perm_s1", "perm_s2", "perm_s3")
                     if pby[v][f]["pred"] == pby[v][f]["gold"]) / 3.0
                for f in pfiles) / len(pfiles)
check("Perm per-clip mean", mean_perm, 0.5925925925925926, 1e-6)

# record completeness for the new runs
new_dirs = sorted({p for p in (ROOT / "results/eval_realcount").glob("clean_*")} |
                  {p for p in (ROOT / "results/eval_realcount").glob("seed_*")} |
                  {p for p in (ROOT / "results/eval_count_v4").glob("clean_*")} |
                  {p for p in (ROOT / "results/eval_count_v4").glob("seed_*")})
for d in new_dirs:
    rel = d.relative_to(ROOT).as_posix()
    s, rs = summary(rel), records(rel)
    if s and rs:
        check_eq(f"records length {rel}", len(rs), s["n"])

# ---------------------------------------------------------------- Appendix D
check("AppD ft2 reader REALCOUNT", summary("results/eval_realcount/p04_head_e2_ft2")["overall"], 0.6111)
check("AppD ft4 reader REALCOUNT", summary("results/eval_realcount/p04_head_e2_ft4")["overall"], 0.6667)
check("AppD ft4-retrained reader REALCOUNT", summary("results/eval_realcount/p04_ft4_e2_final")["overall"], 0.7222)
check("AppD ft4-retrained reader v4", summary("results/eval_count_v4/p04_ft4_e2_final")["overall"], 0.4167)
for seed, want in enumerate([0.6667, 0.6667, 0.7778]):
    check(f"AppD v3b ctx1_abs16 seed{seed}",
          summary(f"results/eval_realcount/p04_head_e2_v3b_ctx1abs16_seed{seed}")["overall"], want)
check("AppD v3b ctx1_abs16", summary("results/eval_realcount/p04_head_e2_v3b_ctx1abs16")["overall"], 0.7778)
check("AppD v3b d1_abs8", summary("results/eval_realcount/p04_head_e2_v3b_d1abs8")["overall"], 0.7222)
check("AppD v3 d1_abs8", summary("results/eval_realcount/p04_head_e2_v3d1abs8")["overall"], 0.6111)
check("AppD v3 ad1_abs8", summary("results/eval_realcount/p04_head_e2_v3ad1abs8")["overall"], 0.3889)

# ---------------------------------------------------------------- set composition / audit
man = [json.loads(line) for line in
       (ROOT / "data/realcount_v1/manifest_eval.jsonl").read_text().splitlines() if line.strip()]
kc = {k: sum(1 for r in man if r["k"] == k) for k in (1, 2, 3)}
check_eq("REALCOUNT n", len(man), 18)
check_eq("REALCOUNT k=1/2/3", f"{kc[1]}/{kc[2]}/{kc[3]}", "5/7/6")
av = json.loads((ROOT / "data/realcount_v1/audit_verdicts.json").read_text())
check_eq("audit accepted/audited", f"{av.get('accepted')}/{av.get('audited')}", "18/78")

mix = [json.loads(line) for line in
       (ROOT / "data/realcount_v1/manifest_train_expanded.jsonl").read_text().splitlines() if line.strip()]
ck = {k: sum(1 for r in mix if r["k"] == k) for k in (1, 2, 3)}
check_eq("expanded set n", len(mix), 145)
check_eq("expanded set k=1/2/3", f"{ck[1]}/{ck[2]}/{ck[3]}", "28/65/52")

# by-k checks
eval_k = {r["file"]: r["k"] for r in man}
d = {}
for r in records("results/eval_realcount/peft_lora_expanded"):
    k = eval_k[r["file"]]
    d.setdefault(k, [0, 0])
    d[k][1] += 1
    d[k][0] += r["pred"] == r["gold"]
check_eq("expanded by-k k=2", f"{d[2][0]}/{d[2][1]}", "5/7")
check_eq("expanded by-k k=3", f"{d[3][0]}/{d[3][1]}", "2/6")

# mode-answer count ("two" in 12/18)
import re
eval_prompt = {r["file"]: r["prompt"] for r in man}
mode2 = 0
for r in records("results/eval_realcount/peft_lora_expanded"):
    pairs = dict(re.findall(r"\(([ABC])\)\s*(\d)", eval_prompt[r["file"]]))
    if pairs.get(r["pred"]) == "2":
        mode2 += 1
check_eq("expanded answers 'two'", mode2, 12)

# ---------------------------------------------------------------- over-budget audit
seq = {}
for f in ("seq_measure2.json", "seq_measure4.json"):
    for o in json.loads((ROOT / "data/realcount_v1" / f).read_text()):
        if "seq" in o:
            seq[o["file"]] = o["seq"]
old = [json.loads(line) for line in
       (ROOT / "data/realcount_v1/manifest_train.jsonl").read_text().splitlines() if line.strip()]
over8 = over_hard = 0
for r in old:
    s_ = seq.get(r["file"])
    if s_ is None:
        continue
    V_ = max(1, min(8, round(r.get("dur_s", 10.0) / 4.0)))
    over8 += s_ + V_ * 196 > 8000
    over_hard += s_ + V_ * 196 > 8757
check_eq("over 8k budget (of 131)", over8, 56)
check_eq("over hard limit 8757 (of 131)", over_hard, 48)

# ---------------------------------------------------------------- control group by-k
kd = {}
for r in records("results/eval_realcount/seqdisj_fixed_e3_gt"):
    k = eval_k[r["file"]]
    kd.setdefault(k, [0, 0])
    kd[k][1] += 1
    kd[k][0] += r["pred"] == r["gold"]
check_eq("seq-disjoint fixed by-k k=1", f"{kd[1][0]}/{kd[1][1]}", "5/5")
check_eq("seq-disjoint fixed by-k k=2", f"{kd[2][0]}/{kd[2][1]}", "7/7")
check_eq("seq-disjoint fixed by-k k=3", f"{kd[3][0]}/{kd[3][1]}", "5/6")

# ---------------------------------------------------------------- probes
bp = json.loads((ROOT / "results/eval_realcount/probes/boundary_probe.json").read_text())
check("boundary AUC (ctx1)", bp["edge_binary_ctx1"]["auc"], 0.620, 1e-3)
check("boundary permutation AUC", bp["edge_binary_perm_ctx1"]["auc"], 0.508, 1e-3)
check("boundary edge recall", bp["edge_binary_ctx1"]["recall"], 0.333, 1e-3)
check("three-class majority", bp["three_class_ctx1"]["majority"], 0.553, 1e-3)
bt = json.loads((ROOT / "results/eval_realcount/probes/boundary_probe_ft.json").read_text())
check("ft probe frozen AUC", bt["frozen"]["auc"], 0.766, 1e-3)
check("ft probe tuned AUC", bt["fine_tuned"]["auc"], 0.766, 1e-3)
check("ft probe frozen recall", bt["frozen"]["recall"], 0.636, 1e-3)

# ---------------------------------------------------------------- record completeness
checked_dirs = [
    "results/eval_count_v4/abase", "results/eval_count_v4/arm0",
    "results/eval_count_v4/arm2_headv2", "results/eval_count_v4/arm2_oracle",
    "results/eval_count_v4/arm1_head", "results/eval_count_v4/run11",
    "results/eval_realcount/rzero_arm2_nosym", "results/eval_realcount/peft_lora_replay",
    "results/eval_realcount/p04_oracle_e3_final", "results/eval_realcount/p04_head_e2_final",
    "results/eval_realcount/ctrl_nosym_e3_nosym",
    "results/eval_realcount/ctrl_seqdisj_e3_gt",
    "results/eval_realcount/ctrl_head_e3_head",
]
for rel in checked_dirs:
    s, recs = summary(rel), records(rel)
    if s and recs:
        check_eq(f"records length {rel}", len(recs), s["n"])

# ---------------------------------------------------------------- report
n_pass = sum(1 for r in rows if r[3] == "PASS")
lines = ["# Result verification", "",
         f"Checks: **{n_pass}/{len(rows)} PASS**.", "",
         "| Check | Expected | Found | Result |", "|---|---|---|---|"]
for name, want, got, res in rows:
    lines.append(f"| {name} | {want} | {got} | {res} |")
(ROOT / "verify_report.md").write_text("\n".join(lines) + "\n")
print(f"{n_pass}/{len(rows)} PASS -> verify_report.md")
fail = [r for r in rows if r[3] == "FAIL"]
for r in fail:
    print("FAIL:", r)
sys.exit(0 if not fail else 1)
