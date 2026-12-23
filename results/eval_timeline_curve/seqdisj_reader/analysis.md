# Timeline corruption / repair analysis

Records: `results/eval_timeline_curve/seqdisj_reader/records.jsonl`  |  valid rows: 378  |  clips: 18

## Sanity checks

- `GT timeline`: 17/18 (94.4%) (paper reference: 94.4% (17/18))
- `Deployed head timeline`: 12/18 (66.7%) (paper reference: 66.7% (12/18))

## Head timeline diagnostics

| condition | mean GT absent | mean pred absent | mean GT trans | mean pred trans | all-present clips |
|---|---|---|---|---|---|
| GT timeline | 6.6 | 6.6 | 3.7 | 3.7 | 0/18 |
| Deployed head timeline | 6.6 | 2.5 | 3.7 | 2.3 | 5/18 |
| Head + exact GT transitions | 6.6 | 2.0 | 3.7 | 3.7 | 7/18 |
| Head + GT boundary windows | 6.6 | 3.2 | 3.7 | 4.3 | 0/18 |
| Head + GT absent slots | 6.6 | 7.2 | 3.7 | 1.8 | 0/18 |
| Head + both repairs | 6.6 | 6.6 | 3.7 | 3.9 | 0/18 |

## GT corruption curve

| condition | mean slot acc | correct | count acc | k=1 | k=2 | k=3 | bF1 | absent recall |
|---|---|---|---|---|---|---|---|---|
| GT timeline | 1.000 | 17/18 (94.4%) | 94.4% | 5/5 / 7/7 / 5/6 | 1.000 | 1.000 |
| GT, 10% random flips | 0.892 | 12/18 (66.7%) | 66.7% | 3/5 / 3/7 / 6/6 | 0.834 | 0.887 |
| GT, 20% random flips | 0.800 | 9/18 (50.0%) | 50.0% | 0/5 / 3/7 / 6/6 | 0.700 | 0.825 |
| GT, 30% random flips | 0.715 | 8/18 (44.4%) | 44.4% | 0/5 / 3/7 / 5/6 | 0.684 | 0.787 |
| GT, 40% random flips | 0.602 | 7/18 (38.9%) | 38.9% | 0/5 / 2/7 / 5/6 | 0.671 | 0.561 |
| GT, 50% random flips | 0.471 | 9/18 (50.0%) | 50.0% | 1/5 / 3/7 / 5/6 | 0.534 | 0.615 |
| GT, transitions +1 slot | 0.727 | 14/18 (77.8%) | 77.8% | 2/5 / 6/7 / 6/6 | 1.000 | 0.761 |
| GT, transitions -1 slot | 0.673 | 16/18 (88.9%) | 88.9% | 5/5 / 6/7 / 5/6 | 1.000 | 0.538 |
| GT, all absent slots filled | 0.651 | 11/18 (61.1%) | 61.1% | 0/5 / 5/7 / 6/6 | 1.000 | 0.000 |
| GT, transitions removed | 0.823 | 14/18 (77.8%) | 77.8% | 5/5 / 6/7 / 3/6 | 0.000 | 1.000 |

## Dose-response: absence vs transition loss

Retention is the fraction of GT absent slots (or GT transition markers) still present in the timeline.

| condition | kind | retention | count acc | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|---|
| GT timeline | absence retained | 1.000 | 94.4% | 5/5 / 7/7 / 5/6 |
| GT, 25% absences dropped | absence retained | 0.741 | 66.7% | 0/5 / 6/7 / 6/6 |
| GT, 50% absences dropped | absence retained | 0.387 | 61.1% | 0/5 / 5/7 / 6/6 |
| GT, 75% absences dropped | absence retained | 0.218 | 55.6% | 0/5 / 4/7 / 6/6 |
| GT, all absent slots filled | absence retained | 0.000 | 61.1% | 0/5 / 5/7 / 6/6 |
| GT, 25% transitions dropped | transition retained | 0.737 | 77.8% | 5/5 / 7/7 / 2/6 |
| GT, 50% transitions dropped | transition retained | 0.378 | 88.9% | 5/5 / 7/7 / 4/6 |
| GT, 75% transitions dropped | transition retained | 0.170 | 77.8% | 5/5 / 7/7 / 2/6 |
| GT, transitions removed | transition retained | 0.000 | 77.8% | 5/5 / 6/7 / 3/6 |

## Head repair decomposition

Δ is measured against the unpatched head timeline; `fixed` = head wrong and variant right, `broke` = head right and variant wrong.

| condition | correct | count acc | fixed | broke | net | mean slot acc | bF1 |
|---|---|---|---|---|---|---|---|
| Deployed head timeline | 12/18 (66.7%) | 66.7% | 0 | 0 | +0 | 0.597 | 0.382 |
| Head + exact GT transitions | 12/18 (66.7%) | 66.7% | 2 | 2 | +0 | 0.754 | 1.000 |
| Head + GT boundary windows | 12/18 (66.7%) | 66.7% | 2 | 2 | +0 | 0.813 | 0.915 |
| Head + GT absent slots | 14/18 (77.8%) | 77.8% | 2 | 0 | +2 | 0.833 | 0.373 |
| Head + both repairs | 17/18 (94.4%) | 94.4% | 5 | 0 | +5 | 0.990 | 0.969 |

## Per-clip matrix

| clip | k | gold | head | +gt_transitions | +patch_boundaries | +patch_absences | +patch_both | head slot | head bF1 | head absent |
|---|---|---|---|---|---|---|---|---|---|---|
| rc_ballet_k2_020.mp4 | 2 | A | Y | Y | Y | Y | Y | 0.73 | 0.80 | 0.00 |
| rc_ballet_k3_040.mp4 | 3 | B | Y | Y | Y | Y | Y | 0.60 | 0.73 | 0.00 |
| rc_bird1_k1_001.mp4 | 1 | A | Y | Y | Y | Y | Y | 0.88 | 1.00 | 1.00 |
| rc_boat_k1_002.mp4 | 1 | A | Y | . | . | Y | Y | 0.09 | 0.00 | 0.00 |
| rc_car1_k1_004.mp4 | 1 | B | Y | . | . | Y | Y | 0.13 | 0.00 | 0.00 |
| rc_freesbiedog_k2_030.mp4 | 2 | B | . | . | . | . | . | 0.82 | 0.00 | 0.33 |
| rc_helicopter_k1_011.mp4 | 1 | C | . | . | . | Y | Y | 0.12 | 0.00 | 0.07 |
| rc_skiing_k2_034.mp4 | 2 | A | Y | Y | Y | Y | Y | 0.83 | 0.00 | 0.00 |
| rc_skiing_k3_053.mp4 | 3 | B | . | Y | Y | . | Y | 0.82 | 0.00 | 0.00 |
| rc_uav1_k2_037.mp4 | 2 | A | Y | Y | Y | Y | Y | 0.52 | 0.29 | 0.14 |
| rc_wingsuit_k2_039.mp4 | 2 | A | Y | Y | Y | Y | Y | 0.52 | 0.00 | 0.11 |
| rc_yamaha_k3_058.mp4 | 3 | C | Y | Y | Y | Y | Y | 0.64 | 1.08 | 0.33 |
| rc_yamaha_k3_059.mp4 | 3 | A | Y | Y | Y | Y | Y | 0.79 | 1.00 | 1.00 |
| rf_bicycle_005.mp4 | 3 | B | Y | Y | Y | Y | Y | 0.72 | 0.73 | 0.60 |
| rf_bicycle_007.mp4 | 2 | A | Y | Y | Y | Y | Y | 0.73 | 1.00 | 0.67 |
| rf_bird1_004.mp4 | 1 | C | . | . | . | Y | Y | 0.82 | 0.00 | 0.86 |
| rf_freesbiedog_001.mp4 | 3 | B | . | Y | Y | . | Y | 0.75 | 0.00 | 0.17 |
| rf_skiing_000.mp4 | 2 | B | . | . | . | . | Y | 0.23 | 0.25 | 0.00 |

## Correlations across non-GT records

- point-biserial (Pearson) reader-correct vs `slot_acc`: r = +0.360 (n=360)
- point-biserial (Pearson) reader-correct vs `boundary_f1`: r = +0.118 (n=360)
- point-biserial (Pearson) reader-correct vs `absent_recall`: r = +0.131 (n=360)

