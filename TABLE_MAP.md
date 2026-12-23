# Table/cell → record → config → verifier map (v2.1, 2026-12-23)

Every number in the current manuscript is checked by `verify_results.py`.
Checks marked **records** recompute the value from `records.jsonl` (per-sample
pred/Gold) rather than trusting `summary.json`; the summary is then compared
against the same expected value.

## Main / old-archive tables (v1 results)

| Paper table | Cells | Result dirs | Config / provenance | Verifier |
|---|---|---|---|---|
| Table 1 `tab:boundary` | 46.7, 48.3, 43.3, 33.3 | `results/eval_count_v4/{run11,t1,base30b_plain,e2c_plain}` | `configs/{run11,t1,...}.json` | T1 checks |
| Table 2 `tab:main` | A-base, arm0, arm1, arm2-oracle, arm2-head-v2, controls | `results/eval_count_v4/{abase,arm0,arm1_head,arm2_oracle,arm2_headv2,...}` | `configs/{abase_run,arm0_run,arm1_run,arm2_run,arm3_run}.json` | T2 + text-only controls |
| Table 3 `tab:real` | 50.0, 55.6, 50.0, 44.4, 44.4, probes (P1 72.8; detector v1 slot 58.0) | `results/eval_realcount/{rzero_run11,rzero_arm2_nosym,rsym_oracle_arm2_cap50,rsym_deploy_arm2_realv2cap50,rzero_30b}`; `results/eval_realcount/probes/` | configs + probe JSON | T3 + probe checks |
| Table 4 `tab:ceiling` | six levers (1 epoch) | `results/eval_realcount/peft_lora_{replay,noreplay,expanded}`, `conn_real145`, `loc_real143`, `vm2_real145` + v4 counterparts | configs | T4 checks |
| Table 5 `tab:paired` | paired symbol training at 1 epoch: zero-shot 44.4/50.0; clean head-trained 50.0/61.1; clean oracle-trained 44.4/44.4; v4 oracle 65.0 | `results/eval_realcount/{rsym_deploy_arm2_realv2cap50,rsym_oracle_arm2_cap50,clean_head_e1_head,clean_head_e1_gt,clean_oracle_e1_head,clean_oracle_e1_gt}`; `results/eval_count_v4/clean_oracle_e1_gt` | `configs_clean/peft_lora_clean_{head,oracle}_e1.json`; zero-shot configs under `configs/` | T5 checks (clean e1 records + summary) |
| Transfer section | v1x 61.1/76.7/71.1/72.2/71.1 | `results/eval_count_v1x/{unfz_run11,abase_run,arm1_run,arm2_run,arm3_run}` | configs | transfer checks |
| Appendix D | pre-clean 72.2 etc. (legacy) | `results/eval_realcount/p04_*` | v1 configs | Appendix D checks; legacy pair check |

## Corrected-prompt tables (new in v2)

| Paper table | Cells | Result dirs | Config | Verifier |
|---|---|---|---|---|
| Table 6 `tab:curve` | 1-epoch oracle 44.4/65.0; 3-epoch full-145 100/73.3; 3-epoch seq-disjoint 94.4/85.0; no-symbol 50/61.7; random-symbol 61.1/58.3; deployed head @head 61.1/53.3; head @GT 77.8; seq-disjoint @head 66.7 | `results/eval_realcount/clean_{oracle_e1_gt,oracle_e3_gt,seqdisj_e3_gt,nosym_e3_nosym,shuf_e3_gt,head_e2_head,head_e2_gt,seqdisj_e3_head}`; `results/eval_count_v4/clean_{oracle_e1_gt,oracle_e3_gt,seqdisj_e3_gt,nosym_e3_nosym,shuf_e3_gt,head_e2_head}` | `configs_clean/peft_lora_clean_{oracle_e1,oracle_e3,seqdisj_e3,nosym_e3,shuf_e3,head_e2}.json` | T6 (records + summary) |
| Table 7 `tab:seedvar` | seed 42/43/44 values (RC and v4) | `results/eval_realcount/{clean,seed}_head_e2_*`, `{clean,seed}_oracle_e3*`, `{clean,seed}_seqdisj_e3*`, `{clean,seed}_shuf_e3*`; same under `eval_count_v4/` | `configs_clean/*_s43.json`, `*_s44.json`; seed-42 configs above; `peft_lora_clean_shuf_e3_s43_rerun.json` for `seed_shuf_e3_s43_gt` | T7 (records + summary) |
| Table 8 `tab:timeline` | reader and parser on 7 timeline conditions; 21-condition sensitivity | `results/eval_timeline_curve/seqdisj_reader/records.jsonl` (variants); `results/eval_realcount/parser_baseline.json` | timeline variant generation in `scripts/eval_timeline_curve.py`; parser in `scripts/eval_parser_baseline.py` | T8: reader from records; parser raw = `#+` runs, clamped = `min(3,max(1,raw))` recomputed from each record's timeline |
| Table 9 `tab:lasot` | GT 12/16, head 10/16, +abs 9/16, +both 11/16; absent recall | `results/eval_realcount2_lasot/{gt_seqdisj,head_seqdisj,curve_seqdisj}` | `data/realcount2_lasot/manifest_realcount2_lasot_expanded.jsonl`; same VOT sequence-disjoint reader | T9 (records + absent recall) |
| Cross-VLM appendix | 6/18, 6/18, 7/18, 7/18; 18/18 and 17/18 identity | `results/p1_cross_vlm/qwen25vl_{none,gt_synthetic_note,gt_generic_note,shuffled}.json` | Qwen2.5-VL-7B-Instruct, no training | Cross-VLM checks |
| Test-time permutation (Appendix C, 2026-12-22) | ori 11/18; perm mean 10.7/18 (3 seeds); none 7/18; gt 14/18; gt_perm 9/18 | `results/eval_timeline_curve/permutation/reader_deployed` + `reader_deployed_none`; `timelines_perm.json` | `results/peft_lora_clean_head_e2/ckpt_final.pt` + `scripts/eval_timeline_curve.py` | Perm checks: per-seed counts, per-clip mean, none/gt/gt_perm |
| Audit / set composition | n=18 (5/7/6), 18/78, 145 (28/65/52) | `data/realcount_v1/{manifest_eval.jsonl,audit_verdicts.json,manifest_train_expanded.jsonl}` | — | composition/audit checks |

## Notes

- **Pre-correction vs corrected:** results named `p04_*`, `ctrl_*`, `seqdisj_fixed_*`, `oracle_fixed_*`
  are the v1 pre-correction archive. They remain in the package for transparency and for
  Appendix D prose (pre-clean 72.2%), but Tables 6–7 use the `clean_*` / `seed_*` runs only.
- **Initial checkpoint:** corrected runs initialize from `results/arm2_run/ckpt_final.pt`
  (2.1 GB, not shipped; `configs_clean/*.json` records the `init_ckpt` path). The synthetic
  arms init from `results/unfz_run10/ckpt_final.pt`, which is missing. Full retraining from
  scratch is therefore not reproducible from this package alone; archived per-sample records,
  configs, and released heads are.
- **Absent clips:** raw VOT/TempCompass/LaSOT videos are not redistributed; manifests name
  every clip/window, and the data factories rebuild synthetic clips.
- **Parser clamping:** the paper reports raw and clamped parser scores; the verifier computes
  both from each record's `timeline` and compares with `k` (the gold episode count), which is
  equivalent to the option letter because the manifest maps counts to letters.
