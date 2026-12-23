# Result verification

Checks: **254/254 PASS**.

| Check | Expected | Found | Result |
|---|---|---|---|
| T1 prior checkpoint (run11) | 0.4667 | 0.4667 | PASS |
| T1 no-fast-flow retrain (t1) | 0.4833 | 0.4833 | PASS |
| T1 30B zero-shot | 0.4333 | 0.433 | PASS |
| T1 30B expert-LoRA | 0.3333 | 0.333 | PASS |
| T2 A-base | 0.5167 | 0.5167 | PASS |
| T2 arm0 (+localization) | 0.6167 | 0.6167 | PASS |
| T2 arm1 (+symbols, head v1) | 0.6333 | 0.6333 | PASS |
| T2 arm2 oracle timelines | 0.6667 | 0.6667 | PASS |
| T2 arm2 deployed head v2 | 0.65 | 0.65 | PASS |
| arm1 symbols withheld | 0.55 | 0.55 | PASS |
| arm1 oracle timelines | 0.6167 | 0.6167 | PASS |
| arm3 head == oracle (head) | 0.6 | 0.6 | PASS |
| arm3 head == oracle (oracle) | 0.6 | 0.6 | PASS |
| prior + unseen symbols | 0.45 | 0.45 | PASS |
| v1x prior (run11) | 0.6111 | 0.6111 | PASS |
| v1x A-base | 0.7667 | 0.7667 | PASS |
| v1x arm1 | 0.7111 | 0.7111 | PASS |
| v1x arm2 | 0.7222 | 0.7222 | PASS |
| v1x arm3 | 0.7111 | 0.7111 | PASS |
| T3 run11 reader | 0.5 | 0.5 | PASS |
| T3 arm2 no symbols | 0.5556 | 0.5556 | PASS |
| T3 arm2 + oracle timelines (cap50) | 0.5 | 0.5 | PASS |
| T3 arm2 + head timelines (v2, cap50) | 0.4444 | 0.4444 | PASS |
| T3 30B zero-shot | 0.4444 | 0.4444 | PASS |
| R-probe P1 slot presence | 0.7279 | 0.7279 | PASS |
| R-probe P1 majority | 0.7136 | 0.7136 | PASS |
| R-probe P2 global count | 0.3333 | 0.3333 | PASS |
| R-probe P2 duration-only | 0.3333 | 0.3333 | PASS |
| R detector v1 slot (Table 3) | 0.5801 | 0.5800970873786407 | PASS |
| R detector v2 slot (deployed) | 0.6141 | 0.6141 | PASS |
| Synthetic head v2 slot (64.7->81.6) | 0.8163 | 0.8163265306122449 | PASS |
| T4 arm2 REALCOUNT | 0.5556 | 0.5556 | PASS |
| T4 arm2 v4 | 0.5333 | 0.5333 | PASS |
| T4 LoRA+replay REALCOUNT | 0.2778 | 0.2778 | PASS |
| T4 LoRA+replay v4 | 0.5667 | 0.5667 | PASS |
| T4 LoRA no replay REALCOUNT | 0.5 | 0.5 | PASS |
| T4 LoRA no replay v4 | 0.5167 | 0.5167 | PASS |
| T4 LoRA 145 REALCOUNT | 0.5 | 0.5 | PASS |
| T4 LoRA 145 v4 | 0.5833 | 0.5833 | PASS |
| T4 connector REALCOUNT | 0.4444 | 0.4444 | PASS |
| T4 connector v4 | 0.5 | 0.5 | PASS |
| T4 localization REALCOUNT | 0.4444 | 0.4444 | PASS |
| T4 localization v4 | 0.6167 | 0.6167 | PASS |
| T4 encoder REALCOUNT | 0.4444 | 0.4444 | PASS |
| T4 encoder v4 | 0.5167 | 0.5167 | PASS |
| arm0 loc recall@IoU.5 | 0.844 | 0.844 | PASS |
| arm0 loc precision@IoU.5 | 0.697 | 0.697 | PASS |
| loc-real boundary recall | 0.189 | 0.189 | PASS |
| loc-real k match | 0.556 | 0.556 | PASS |
| T5 zero-shot, head test | 0.4444 | 0.4444 | PASS |
| T5 zero-shot, GT test | 0.5 | 0.5 | PASS |
| T5 head-trained @ head | 0.5 | 0.5 | PASS |
| T5 head-trained @ GT | 0.6111 | 0.6111 | PASS |
| T5 GT-trained @ GT | 0.4444 | 0.4444 | PASS |
| T5 GT-trained @ head | 0.4444 | 0.4444 | PASS |
| T5 no symbols (head ckpt) | 0.5 | 0.5 | PASS |
| T5 v4 head-trained no symbols | 0.6333 | 0.6333 | PASS |
| T5 v4 GT-trained no symbols | 0.6 | 0.6 | PASS |
| T5 v4 head-trained @ head | 0.65 | 0.65 | PASS |
| T5 v4 head-trained @ GT | 0.6667 | 0.6667 | PASS |
| T5 v4 clean 1-epoch oracle @ GT | 0.65 | 0.65 | PASS |
| T5 v4 GT-trained @ head | 0.5833 | 0.5833 | PASS |
| T5 timeline invariance (GT-trained) | 18 | 18 | PASS |
| T6 1-epoch oracle corrected (records) | 8/18 | 8/18 | PASS |
| T6 1-epoch oracle corrected (summary) | 0.4444444444444444 | 0.4444 | PASS |
| T6 1-epoch oracle corrected v4 (records) | 39/60 | 39/60 | PASS |
| T6 1-epoch oracle corrected v4 (summary) | 0.65 | 0.65 | PASS |
| T6 3-epoch oracle full-145 (records) | 18/18 | 18/18 | PASS |
| T6 3-epoch oracle full-145 (summary) | 1.0 | 1.0 | PASS |
| T6 3-epoch oracle full-145 v4 (records) | 44/60 | 44/60 | PASS |
| T6 3-epoch oracle full-145 v4 (summary) | 0.7333333333333333 | 0.7333 | PASS |
| T6 3-epoch oracle seq-disjoint (records) | 17/18 | 17/18 | PASS |
| T6 3-epoch oracle seq-disjoint (summary) | 0.9444444444444444 | 0.9444 | PASS |
| T6 3-epoch oracle seq-disjoint v4 (records) | 51/60 | 51/60 | PASS |
| T6 3-epoch oracle seq-disjoint v4 (summary) | 0.85 | 0.85 | PASS |
| T6 3-epoch no symbols (records) | 9/18 | 9/18 | PASS |
| T6 3-epoch no symbols (summary) | 0.5 | 0.5 | PASS |
| T6 3-epoch no symbols v4 (records) | 37/60 | 37/60 | PASS |
| T6 3-epoch no symbols v4 (summary) | 0.6166666666666667 | 0.6167 | PASS |
| T6 3-epoch random-symbol train (records) | 11/18 | 11/18 | PASS |
| T6 3-epoch random-symbol train (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T6 3-epoch random-symbol train v4 (records) | 35/60 | 35/60 | PASS |
| T6 3-epoch random-symbol train v4 (summary) | 0.5833333333333334 | 0.5833 | PASS |
| T6 2-epoch deployed head @head (records) | 11/18 | 11/18 | PASS |
| T6 2-epoch deployed head @head (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T6 2-epoch deployed head @head v4 (records) | 32/60 | 32/60 | PASS |
| T6 2-epoch deployed head @head v4 (summary) | 0.5333333333333333 | 0.5333 | PASS |
| T6 2-epoch deployed head @GT (records) | 14/18 | 14/18 | PASS |
| T6 2-epoch deployed head @GT (summary) | 0.7777777777777778 | 0.7778 | PASS |
| T6 3-epoch seq-disjoint @head (records) | 12/18 | 12/18 | PASS |
| T6 3-epoch seq-disjoint @head (summary) | 0.6666666666666666 | 0.6667 | PASS |
| legacy pre-clean deployed pair (Appendix D prose) | 0.7222 | 0.7222 | PASS |
| T7 deployed head @head s42 (records) | 11/18 | 11/18 | PASS |
| T7 deployed head @head s42 (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T7 deployed head @head s43 (records) | 11/18 | 11/18 | PASS |
| T7 deployed head @head s43 (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T7 deployed head @head s44 (records) | 11/18 | 11/18 | PASS |
| T7 deployed head @head s44 (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T7 deployed head @GT s42 (records) | 14/18 | 14/18 | PASS |
| T7 deployed head @GT s42 (summary) | 0.7777777777777778 | 0.7778 | PASS |
| T7 deployed head @GT s43 (records) | 13/18 | 13/18 | PASS |
| T7 deployed head @GT s43 (summary) | 0.7222222222222222 | 0.7222 | PASS |
| T7 deployed head @GT s44 (records) | 16/18 | 16/18 | PASS |
| T7 deployed head @GT s44 (summary) | 0.8888888888888888 | 0.8889 | PASS |
| T7 random-symbol @GT s42 (records) | 11/18 | 11/18 | PASS |
| T7 random-symbol @GT s42 (summary) | 0.6111111111111112 | 0.6111 | PASS |
| T7 random-symbol @GT s43 (records) | 12/18 | 12/18 | PASS |
| T7 random-symbol @GT s43 (summary) | 0.6666666666666666 | 0.6667 | PASS |
| T7 full oracle @GT s42 (records) | 18/18 | 18/18 | PASS |
| T7 full oracle @GT s42 (summary) | 1.0 | 1.0 | PASS |
| T7 full oracle @GT s43 (records) | 18/18 | 18/18 | PASS |
| T7 full oracle @GT s43 (summary) | 1.0 | 1.0 | PASS |
| T7 seq oracle @GT s42 (records) | 17/18 | 17/18 | PASS |
| T7 seq oracle @GT s42 (summary) | 0.9444444444444444 | 0.9444 | PASS |
| T7 seq oracle @GT s43 (records) | 17/18 | 17/18 | PASS |
| T7 seq oracle @GT s43 (summary) | 0.9444444444444444 | 0.9444 | PASS |
| T7 v4 full oracle s42 (records) | 44/60 | 44/60 | PASS |
| T7 v4 full oracle s42 (summary) | 0.7333333333333333 | 0.7333 | PASS |
| T7 v4 full oracle s43 (records) | 51/60 | 51/60 | PASS |
| T7 v4 full oracle s43 (summary) | 0.85 | 0.85 | PASS |
| T7 v4 seq oracle s42 (records) | 51/60 | 51/60 | PASS |
| T7 v4 seq oracle s42 (summary) | 0.85 | 0.85 | PASS |
| T7 v4 seq oracle s43 (records) | 45/60 | 45/60 | PASS |
| T7 v4 seq oracle s43 (summary) | 0.75 | 0.75 | PASS |
| T7 v4 deployed head s42 (records) | 32/60 | 32/60 | PASS |
| T7 v4 deployed head s42 (summary) | 0.5333333333333333 | 0.5333 | PASS |
| T7 v4 deployed head s43 (records) | 36/60 | 36/60 | PASS |
| T7 v4 deployed head s43 (summary) | 0.6 | 0.6 | PASS |
| T7 v4 deployed head s44 (records) | 30/60 | 30/60 | PASS |
| T7 v4 deployed head s44 (summary) | 0.5 | 0.5 | PASS |
| T7 v4 random-symbol s42 (records) | 35/60 | 35/60 | PASS |
| T7 v4 random-symbol s42 (summary) | 0.5833333333333334 | 0.5833 | PASS |
| T7 v4 random-symbol s43 (records) | 38/60 | 38/60 | PASS |
| T7 v4 random-symbol s43 (summary) | 0.6333333333333333 | 0.6333 | PASS |
| T8 gt reader | 17/18 | 17/18 | PASS |
| T8 gt parser raw | 18/18 | 18/18 | PASS |
| T8 gt parser clamped | 18/18 | 18/18 | PASS |
| T8 gt_all_present reader | 11/18 | 11/18 | PASS |
| T8 gt_all_present parser raw | 0/18 | 0/18 | PASS |
| T8 gt_all_present parser clamped | 6/18 | 6/18 | PASS |
| T8 gt_no_transitions reader | 14/18 | 14/18 | PASS |
| T8 gt_no_transitions parser raw | 13/18 | 13/18 | PASS |
| T8 gt_no_transitions parser clamped | 13/18 | 13/18 | PASS |
| T8 head reader | 12/18 | 12/18 | PASS |
| T8 head parser raw | 9/18 | 9/18 | PASS |
| T8 head parser clamped | 11/18 | 11/18 | PASS |
| T8 head_patch_absences reader | 14/18 | 14/18 | PASS |
| T8 head_patch_absences parser raw | 11/18 | 11/18 | PASS |
| T8 head_patch_absences parser clamped | 13/18 | 13/18 | PASS |
| T8 head_patch_boundaries reader | 12/18 | 12/18 | PASS |
| T8 head_patch_boundaries parser raw | 7/18 | 7/18 | PASS |
| T8 head_patch_boundaries parser clamped | 11/18 | 11/18 | PASS |
| T8 head_patch_both reader | 17/18 | 17/18 | PASS |
| T8 head_patch_both parser raw | 14/18 | 14/18 | PASS |
| T8 head_patch_both parser clamped | 16/18 | 16/18 | PASS |
| T8 gt_flip_10 reader | 12/18 | 12/18 | PASS |
| T8 gt_flip_10 parser raw | 6/18 | 6/18 | PASS |
| T8 gt_flip_10 parser clamped | 10/18 | 10/18 | PASS |
| T8 number of corruption variants | 21 | 21 | PASS |
| T9 GT (records) | 12/16 | 12/16 | PASS |
| T9 GT absent recall | 1.0 | 1.0 | PASS |
| T9 head (records) | 10/16 | 10/16 | PASS |
| T9 head absent recall | 0.3268625 | 0.3268625 | PASS |
| T9 +abs (records) | 9/16 | 9/16 | PASS |
| T9 +abs absent recall | 1.0 | 1.0 | PASS |
| T9 +both (records) | 11/16 | 11/16 | PASS |
| T9 +both absent recall | 1.0 | 1.0 | PASS |
| Cross-VLM none correct | 6/18 | 6/18 | PASS |
| Cross-VLM gt_synthetic_note correct | 6/18 | 6/18 | PASS |
| Cross-VLM gt_generic_note correct | 7/18 | 7/18 | PASS |
| Cross-VLM shuffled correct | 7/18 | 7/18 | PASS |
| Cross-VLM none==gt preds | 18 | 18 | PASS |
| Cross-VLM none==generic preds | 17 | 17 | PASS |
| Perm ori | 11/18 | 11/18 | PASS |
| Perm gt | 14/18 | 14/18 | PASS |
| Perm gt_perm | 9/18 | 9/18 | PASS |
| Perm perm_s1 | 11/18 | 11/18 | PASS |
| Perm perm_s2 | 11/18 | 11/18 | PASS |
| Perm perm_s3 | 10/18 | 10/18 | PASS |
| Perm none | 7/18 | 7/18 | PASS |
| Perm per-clip mean | 0.5925925925925926 | 0.5925925925925926 | PASS |
| records length results/eval_count_v4/clean_head_e2_head | 60 | 60 | PASS |
| records length results/eval_count_v4/clean_nosym_e3_nosym | 60 | 60 | PASS |
| records length results/eval_count_v4/clean_oracle_e1_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/clean_oracle_e3_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/clean_seqdisj_e3_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/clean_shuf_e3_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/seed_head_e2_s43_head | 60 | 60 | PASS |
| records length results/eval_count_v4/seed_head_e2_s44_head | 60 | 60 | PASS |
| records length results/eval_count_v4/seed_oracle_e3_s43_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/seed_seqdisj_e3_s43_gt | 60 | 60 | PASS |
| records length results/eval_count_v4/seed_shuf_e3_s43_gt | 60 | 60 | PASS |
| records length results/eval_realcount/clean_head_e1_gt | 18 | 18 | PASS |
| records length results/eval_realcount/clean_head_e1_head | 18 | 18 | PASS |
| records length results/eval_realcount/clean_head_e2_gt | 18 | 18 | PASS |
| records length results/eval_realcount/clean_head_e2_head | 18 | 18 | PASS |
| records length results/eval_realcount/clean_nosym_e3_nosym | 18 | 18 | PASS |
| records length results/eval_realcount/clean_oracle_e1_gt | 18 | 18 | PASS |
| records length results/eval_realcount/clean_oracle_e1_head | 18 | 18 | PASS |
| records length results/eval_realcount/clean_oracle_e3_gt | 18 | 18 | PASS |
| records length results/eval_realcount/clean_seqdisj_e3_gt | 18 | 18 | PASS |
| records length results/eval_realcount/clean_seqdisj_e3_head | 18 | 18 | PASS |
| records length results/eval_realcount/clean_shuf_e3_gt | 18 | 18 | PASS |
| records length results/eval_realcount/seed_head_e2_s43_gt | 18 | 18 | PASS |
| records length results/eval_realcount/seed_head_e2_s43_head | 18 | 18 | PASS |
| records length results/eval_realcount/seed_head_e2_s44_gt | 18 | 18 | PASS |
| records length results/eval_realcount/seed_head_e2_s44_head | 18 | 18 | PASS |
| records length results/eval_realcount/seed_oracle_e3_s43_gt | 18 | 18 | PASS |
| records length results/eval_realcount/seed_seqdisj_e3_s43_gt | 18 | 18 | PASS |
| records length results/eval_realcount/seed_shuf_e3_s43_gt | 18 | 18 | PASS |
| AppD ft2 reader REALCOUNT | 0.6111 | 0.6111 | PASS |
| AppD ft4 reader REALCOUNT | 0.6667 | 0.6667 | PASS |
| AppD ft4-retrained reader REALCOUNT | 0.7222 | 0.7222 | PASS |
| AppD ft4-retrained reader v4 | 0.4167 | 0.4167 | PASS |
| AppD v3b ctx1_abs16 seed0 | 0.6667 | 0.6667 | PASS |
| AppD v3b ctx1_abs16 seed1 | 0.6667 | 0.6667 | PASS |
| AppD v3b ctx1_abs16 seed2 | 0.7778 | 0.7778 | PASS |
| AppD v3b ctx1_abs16 | 0.7778 | 0.7778 | PASS |
| AppD v3b d1_abs8 | 0.7222 | 0.7222 | PASS |
| AppD v3 d1_abs8 | 0.6111 | 0.6111 | PASS |
| AppD v3 ad1_abs8 | 0.3889 | 0.3889 | PASS |
| REALCOUNT n | 18 | 18 | PASS |
| REALCOUNT k=1/2/3 | 5/7/6 | 5/7/6 | PASS |
| audit accepted/audited | 18/78 | 18/78 | PASS |
| expanded set n | 145 | 145 | PASS |
| expanded set k=1/2/3 | 28/65/52 | 28/65/52 | PASS |
| expanded by-k k=2 | 5/7 | 5/7 | PASS |
| expanded by-k k=3 | 2/6 | 2/6 | PASS |
| expanded answers 'two' | 12 | 12 | PASS |
| over 8k budget (of 131) | 56 | 56 | PASS |
| over hard limit 8757 (of 131) | 48 | 48 | PASS |
| seq-disjoint fixed by-k k=1 | 5/5 | 5/5 | PASS |
| seq-disjoint fixed by-k k=2 | 7/7 | 7/7 | PASS |
| seq-disjoint fixed by-k k=3 | 5/6 | 5/6 | PASS |
| boundary AUC (ctx1) | 0.62 | 0.62 | PASS |
| boundary permutation AUC | 0.508 | 0.508 | PASS |
| boundary edge recall | 0.333 | 0.333 | PASS |
| three-class majority | 0.553 | 0.553 | PASS |
| ft probe frozen AUC | 0.766 | 0.766 | PASS |
| ft probe tuned AUC | 0.766 | 0.766 | PASS |
| ft probe frozen recall | 0.636 | 0.636 | PASS |
| records length results/eval_count_v4/abase | 60 | 60 | PASS |
| records length results/eval_count_v4/arm0 | 60 | 60 | PASS |
| records length results/eval_count_v4/arm2_headv2 | 60 | 60 | PASS |
| records length results/eval_count_v4/arm2_oracle | 60 | 60 | PASS |
| records length results/eval_count_v4/arm1_head | 60 | 60 | PASS |
| records length results/eval_count_v4/run11 | 60 | 60 | PASS |
| records length results/eval_realcount/rzero_arm2_nosym | 18 | 18 | PASS |
| records length results/eval_realcount/peft_lora_replay | 18 | 18 | PASS |
| records length results/eval_realcount/p04_oracle_e3_final | 18 | 18 | PASS |
| records length results/eval_realcount/p04_head_e2_final | 18 | 18 | PASS |
| records length results/eval_realcount/ctrl_nosym_e3_nosym | 18 | 18 | PASS |
| records length results/eval_realcount/ctrl_seqdisj_e3_gt | 18 | 18 | PASS |
| records length results/eval_realcount/ctrl_head_e3_head | 18 | 18 | PASS |
