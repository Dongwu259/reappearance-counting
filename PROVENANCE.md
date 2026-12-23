# Provenance note (v1 2026-11-21; v2 addendum 2026-12-22)

The synthetic-arm configs (`configs/abase_run.json`, `arm0_run.json`, `arm1_run.json`,
`arm2_run.json`, `arm3_run.json`) replay from `results/unfz_run10/ckpt_final.pt`, a base
connector checkpoint that is **not included** in this package and is no longer present in the
working tree (the 2026-11-11 cleanup removed the `results/unfz_run*` directories; only training
logs remain).

Consequently:

- `verify_results.py` still re-derives every table value from the archived per-run records and
  trained checkpoints included here (122/122 PASS).
- End-to-end **retraining** of the synthetic arms from the base connector is not reproducible from
  this package alone. The arm2 trained checkpoint is included; the pre-training init is not.
- The paper's reported synthetic-arm numbers are archived records, not a claim that the base
  connector can be rebuilt from this package.

This note is part of the package; do not remove it when rebuilding the zip.


## v2 addendum (2026-12-22)

- v2 adds the corrected-prompt retrain results (`clean_*`), seed 43/44 runs
  (`seed_*`), timeline/parser records (`results/eval_timeline_curve/seqdisj_reader`),
  LaSOT pilot records (`results/eval_realcount2_lasot`), and cross-VLM records
  (`results/p1_cross_vlm`). `configs_clean/*.json` were extracted from the
  corresponding `peft_lora_clean_*/ckpt_final.pt` argument dictionaries.
- Corrected runs initialize from `results/arm2_run/ckpt_final.pt` (2.1 GB, not
  shipped), and `peft_lora_clean_shuf_e3_s43` has no final checkpoint: its
  seed-43 result uses `peft_lora_clean_shuf_e3_s43_rerun/ckpt_final.pt`.
  Full retraining of corrected arms is therefore not reproducible from this
  package alone; per-sample records, configs, and released heads are.
- v2 also includes the 2026-12-22 test-time timeline permutation control (`results/eval_timeline_curve/permutation`; deployed 2-epoch head reader, 3 fixed permutation seeds, no-timeline and GT/GT-permutation controls).
- v1 pre-correction results remain in `results/` for transparency. They are not
  used by Tables 6–7; the v1 verifier (122 checks) is superseded by
  `verify_results.py` v2 (254 checks).
