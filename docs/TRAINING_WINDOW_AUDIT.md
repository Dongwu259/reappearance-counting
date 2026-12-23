# REALCOUNT training-window audit (2026-10-21)

Scope: the 145 training windows in `manifest_train_expanded.jsonl` (145 = 70
`clips_train2` + 75 `clips_train`). The 18 evaluation clips were audited
separately and are not re-audited here.

## Finding 1 — episode-end bug (fixed)

The old `make_realcount_v1.py` candidate builder wrote each episode end as
`abs_start.get(t, n)`. `t` is a *visible-run start*, so the lookup usually
failed and every episode end fell back to the window/sequence end. In the
145-window manifest this produced:

- **64/145 rows with overlapping episodes** (a non-last episode ending at the
  clip end);
- 125/145 rows whose episodes changed after repair (including rounding);
- k was correct in 145/145 rows, but boundaries were wrong.

Repair: `scripts/fix_realcount_train_episodes.py` recomputes every episode from
VOT GT presence (merge absences < 12 frames, keep visible runs >= 30 frames,
episode = visible run, clipped to the window).

- Output: `data/realcount_v1/manifest_train_expanded_fixed.jsonl`
- Report: `data/realcount_v1/episode_repair_report.json`
- After repair: **0 overlapping rows**, **0 non-last episodes ending at the clip
  end**, k preserved for 145/145.
- The same bug is fixed in `make_realcount_v1.py` for future generation.

Affected arms: oracle-timeline training (3-epoch oracle, 3-epoch
sequence-disjoint, 1-epoch oracle). Head-timeline, no-symbol and shuffled-symbol
arms do not consume the manifest episode ends. The oracle arms are being re-run
on the repaired manifest; the paper's 100%/94.4% numbers are provisional until
those runs finish.

## Finding 2 — automated GT consistency (fixed manifest)

`scripts/audit_realcount_train.py` on the repaired manifest:

- 145/145 windows pass k, class mapping, clip existence/length, and exact
  episode-boundary checks (tolerance 0.05 s);
- **0 hard failures**;
- 43 windows carry `uncertain=true` (class/scene ambiguity);
- 25 windows have an episode boundary not near the frame edge (possible
  occlusion rather than exit);
- 59 rows have no `strict_start` field (old `clips_train` rows); their start
  semantics cannot be checked automatically.

Outputs: `data/realcount_v1/audit_train/auto_audit.json`, `auto_audit.md`,
`sheets/*.png`, `verdicts_template.json`.

## Finding 3 — visual spot-check (AI-assisted, not a human blind audit)

Contact sheets were generated for all 43 `uncertain` windows, all automated
warnings and a random confident sample (53 sheets). A spot-check found:

- `tr2_f1_k1_0046`: onboard/first-person race footage; class "赛车" is plausible
  but the viewpoint is the same failure mode rejected in the evaluation audit.
- `tr2_following_*`: the prompt says "骑车的人" (cyclist) but the tracked target
  is a white car; the class mapping for the `following` sequence is wrong.
- `tr2_sitcom_*`, `tr2_freestyle_*`: multiple people in the scene; the tracked
  box is one target, but the prompt/visibility is ambiguous (these are already
  flagged `uncertain`).

This is not a substitute for the author's blind review. The 43 `uncertain`
windows should be either (a) reviewed and accepted, (b) reclassified (at least
`following` -> 汽车), or (c) excluded. Excluding all 43 leaves 102 windows
(k=14/48/40), so the current 145-window training set trades k-balance for
ambiguity.

## Impact on the paper

- The episode-end bug is a genuine data-integrity finding; it belongs in
  Appendix A as a fourth finding once the repaired oracle numbers are in.
- Head v2 uses GT spans computed directly from presence in
  `train_presence_head_real_v2.py`, not the manifest episodes, so the deployed
  detector's training labels are unaffected. The localization builder
  (`make_realcount_loc.py`) already recomputes episodes from GT and is also
  unaffected.
- The `following` class mismatch is a training-prompt error, not an evaluation
  label error; it should be disclosed or fixed before the final training run.
- The paper's Limitations should say that 43/145 training windows carry an
  uncertainty flag and that the audit is AI-assisted; do not claim that training
  windows are "fully verified".

## Recommended next actions

1. Wait for `results/peft_lora_oracle_fixed_e3` and `..._seqdisj_fixed_e3` and
   `..._e1`; compare with 100%/94.4%/50%.
2. Reclassify `following` and either exclude the single `f1` first-person window
   or mark it as a domain caveat; if excluding changes the training set, rerun
   the deployment head + reader pair before publishing.
3. Add the fourth finding and the training-window audit table to Appendix A.
4. Do not upload the arXiv preprint until these numbers are final.
