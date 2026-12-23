# Per-clip attribution (deployed head timeline)

Categories: {'head-correct': 10, 'boundary-harmful': 2, 'reader/residual': 1, 'absence-only': 2, 'boundary-only': 2, 'joint': 1}

| clip | k | gold | head | correct | slot | bF1 | absR | GT abs/head abs | GT trans/head trans | +bd | +abs | +both | category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rc_ballet_k2_020.mp4 | 2 | A | A | Y | 0.73 | 0.80 | 0.00 | 1/2 | 3/2 | Y | Y | Y | head-correct |
| rc_ballet_k3_040.mp4 | 3 | B | B | Y | 0.60 | 0.73 | 0.00 | 2/3 | 6/5 | Y | Y | Y | head-correct |
| rc_bird1_k1_001.mp4 | 1 | A | A | Y | 0.88 | 1.00 | 1.00 | 13/14 | 1/1 | Y | Y | Y | head-correct |
| rc_boat_k1_002.mp4 | 1 | A | A | Y | 0.09 | 0.00 | 0.00 | 8/0 | 2/0 | . | Y | Y | boundary-harmful |
| rc_car1_k1_004.mp4 | 1 | B | B | Y | 0.13 | 0.00 | 0.00 | 12/0 | 1/0 | . | Y | Y | boundary-harmful |
| rc_freesbiedog_k2_030.mp4 | 2 | B | C | . | 0.82 | 0.00 | 0.33 | 3/1 | 3/1 | . | . | . | reader/residual |
| rc_helicopter_k1_011.mp4 | 1 | C | B | . | 0.12 | 0.00 | 0.07 | 14/1 | 2/1 | . | Y | Y | absence-only |
| rc_skiing_k2_034.mp4 | 2 | A | A | Y | 0.83 | 0.00 | 0.00 | 1/0 | 4/0 | Y | Y | Y | head-correct |
| rc_skiing_k3_053.mp4 | 3 | B | C | . | 0.82 | 0.00 | 0.00 | 4/0 | 5/1 | Y | . | Y | boundary-only |
| rc_uav1_k2_037.mp4 | 2 | A | A | Y | 0.52 | 0.29 | 0.14 | 7/1 | 3/4 | Y | Y | Y | head-correct |
| rc_wingsuit_k2_039.mp4 | 2 | A | A | Y | 0.52 | 0.00 | 0.11 | 9/4 | 4/0 | Y | Y | Y | head-correct |
| rc_yamaha_k3_058.mp4 | 3 | C | C | Y | 0.64 | 1.08 | 0.33 | 3/2 | 6/7 | Y | Y | Y | head-correct |
| rc_yamaha_k3_059.mp4 | 3 | A | A | Y | 0.79 | 1.00 | 1.00 | 3/5 | 6/6 | Y | Y | Y | head-correct |
| rf_bicycle_005.mp4 | 3 | B | B | Y | 0.72 | 0.73 | 0.60 | 5/3 | 6/5 | Y | Y | Y | head-correct |
| rf_bicycle_007.mp4 | 2 | A | A | Y | 0.73 | 1.00 | 0.67 | 3/2 | 4/4 | Y | Y | Y | head-correct |
| rf_bird1_004.mp4 | 1 | C | A | . | 0.82 | 0.00 | 0.86 | 7/6 | 1/1 | . | Y | Y | absence-only |
| rf_freesbiedog_001.mp4 | 3 | B | A | . | 0.75 | 0.00 | 0.17 | 6/1 | 5/0 | Y | . | Y | boundary-only |
| rf_skiing_000.mp4 | 2 | B | A | . | 0.23 | 0.25 | 0.00 | 17/0 | 4/4 | . | . | Y | joint |
