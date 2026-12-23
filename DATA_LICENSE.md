# Data licence and third-party terms

## Our annotations and records

The following are released under the **Creative Commons Attribution 4.0
International (CC BY 4.0)** licence:

- `data/**/manifest*.jsonl` — prompts, answers, episode labels, window indices;
- `data/realcount_v1/candidates.jsonl`, `episodes.jsonl`,
  `audit_verdicts.json`, `manifest_eval_full60.jsonl`;
- `results/**/summary.json` and `results/**/records.jsonl`;
- the released presence-head weights (`presence_head_v2.pt`,
  `presence_head_real_v2.pt`), to the extent they are copyrightable.

You may share and adapt these files for any purpose, provided you give
appropriate credit, link to the licence, and indicate changes.

## Third-party videos (not redistributed)

**VOT2018-LT / VOT2019-LT.** The REALCOUNT evaluation set is defined by sequence
names, frame windows and episode boundaries. Raw frames are not included. The
VOT data are distributed by the VOT initiative at
<https://www.votchallenge.net/> and are subject to the VOT terms of use
(research use; cite the VOT long-term tracking reports). Derived clips inherit
those terms.

**TempCompass.** The synthetic `count_v4` / `v1x` clips place rendered shapes
over TempCompass backgrounds. Raw videos are not included. TempCompass is
distributed at <https://github.com/llyx97/TempCompass> under its own terms
(research use; cite Liu et al., ACL 2024 Findings). Derived clips inherit those
terms.

**Qwen2.5-Omni and VideoMAE.** Model weights are downloaded separately from
their official repositories and remain under their upstream licences.

## What this means for reuse

- You can reuse and redistribute our manifests, labels, records and head
  weights with attribution.
- You cannot redistribute VOT or TempCompass frames from this package; obtain
  them from the original sources.
- If you regenerate synthetic clips, the resulting videos are derivative of
  TempCompass and are subject to TempCompass's terms, not to CC BY 4.0 alone.

This summary is not legal advice; the upstream licences govern in case of
conflict.
