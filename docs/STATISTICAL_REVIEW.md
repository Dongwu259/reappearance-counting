# Statistical wording review (2026-10-21)

Scope: `submission_icml/main.tex` after control group 1. This file records
wording changes, claim-strength checks, and the one open data-integrity issue
found by the training-window audit.

## Applied changes

1. **Single-seed disclosure.** Limitations (iii) now says main arms are
   single-seed (seed 42) with no seed-variance estimate. The checklist already
   answered this honestly; the paper now states it too.
2. **Uncorrected p-values.** §3 Protocol now says reported p-values are
   uncorrected (no family-wise adjustment) and main contrasts were pre-specified
   in the archived run logs. This covers the six adaptation levers and the
   expanded control set.
3. **Audit attribution.** "fully human-verified" / "human-verified" /
   "three independent raters" were replaced by "blind-audited" /
   "three independent blind review passes". The archived protocol describes
   three independent review passes, not necessarily three human raters. If the
   author personally frame-verified all 18 items, the stronger "human-verified"
   wording can be restored only after that is true.
4. **Claim scope.** Abstract: "the attribution is wrong" -> "this attribution is
   incomplete"; residual-gap sentence now says "detector evidence and the
   reader's match to detector noise, not reader capacity". §7.1: "is not
   same-sequence memorization" -> "is not explained by same-sequence
   memorization"; "the deployment checkpoint is the plateau" -> "consistent with
   a plateau".
5. **Control wording.** 3-epoch head 66.7% is described as "does not improve"
   rather than "lower" (one-clip difference; single seed).

## Claim-strength table

| Claim | Evidence | Wording status |
|---|---|---|
| 46.7 -> 65.0 synthetic repair | n=60; paired bootstrap; p=.008 vs A-base | Strong; unchanged |
| 100% oracle-timeline REALCOUNT | 18/18; single run | Strong but single-seed; "100%" descriptive |
| 94.4% sequence-disjoint | 17/18; 19 non-eval sequences; one k=2 miss | Strong; "not explained by" (not "proof") |
| 72.2% deployed head | 13/18; p=.22 vs baseline | Descriptive; not significant; paper says so |
| 3-epoch head 66.7% | 12/18; one clip below 2-epoch | "does not improve"; no seed variance |
| no-symbol 3-epoch 44.4% | 8/18; two clips below baseline | Descriptive; supports symbol necessity |
| shuffled symbols 55.6% | 10/18; equals baseline | Descriptive; content-free control |
| best unsigned 55.6% vs chance | 10/18; two-sided p=.076, one-sided .043 | Paper already reports both |

## Open issue (must resolve before arXiv)

The training-window audit found a real label bug: 64 of 145 REALCOUNT training
windows had overlapping episodes whose end times were written to the clip end
(old `make_realcount_v1.py` used the wrong map key). The repaired manifest
(`manifest_train_expanded_fixed.jsonl`) has zero overlaps and preserves k for all
145 windows. Oracle-timeline training is being re-run on the repaired manifest;
the paper's 100%/94.4% numbers must be replaced or confirmed before the preprint
is uploaded. No-symbol, shuffled-symbol, and head-timeline controls are
unaffected (they do not consume the manifest episode ends).

If the repaired oracle result differs, update §7.1, Appendix C, the abstract,
Table 6, the audit script, and the Chinese review together. If it is unchanged,
add the finding to Appendix A as a fourth data-integrity finding and update
"three" to "four" in the abstract/contributions/related work.

## Multiple-comparison note

The paper reports uncorrected p-values. The primary contrasts (A-base vs arm0/
arm1/arm2, 1-epoch vs 3-epoch oracle, deployed vs baseline) were specified in the
experiment logs before the runs. The new 3-epoch controls are mechanism checks,
not new primary hypotheses. If a reviewer requests family-wise control, report
Holm-corrected values for the six adaptation levers as a sensitivity analysis;
do not change the primary claims.
