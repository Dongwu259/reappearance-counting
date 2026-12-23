# Repairing Reappearance Counting in Video LLMs — reproducibility package (v2.1)

Reproducibility artifact for the paper *Repairing Reappearance Counting in
Video LLMs and Measuring Its Dependence on Event Evidence* by Dongwu Qian
(Independent Researcher), arXiv:2611.09949v3 (2026-12-23).

> **v2 (2026-12-22).** Adds the corrected-prompt retrain results (Tables 6–7),
> seed variance, timeline/parser records (Table 8), LaSOT pilot (Table 9),
> cross-VLM check, `configs_clean/`, `TABLE_MAP.md`, and an updated
> `verify_results.py` (254 checks, recomputed from per-sample records where
> possible). The v1 archive (2026-11-21) is unchanged; legacy pre-correction
> results (`p04_*`, `ctrl_*`, `seqdisj_fixed_*`) remain in `results/` but are not
> used by Tables 6–7. It also adds the test-time timeline permutation control (Appendix C).
>
> **v2.1 (2026-12-23).** Aligns Tables 3 and 5 to the final protocol (`--slot-cap 50` + REALCOUNT head v2)
> and updates the T5 verifier to the `clean_*_e1_*` records (still 254 checks; 254/254 PASS).

## Citation

If you use this package, please cite the paper:

> Dongwu Qian. *Repairing Reappearance Counting in Video LLMs and Measuring Its
> Dependence on Event Evidence.* arXiv:2611.09949v3, 2026.

A machine-readable `CITATION.cff` is included. Archived on Zenodo:
[10.5281/zenodo.25562596](https://doi.org/10.5281/zenodo.25562596)
(concept DOI: [10.5281/zenodo.25562595](https://doi.org/10.5281/zenodo.25562595)).

This package contains the **data manifests, data factories, training and
evaluation entry points, released detector heads, exact run configurations, and
per-sample records** behind every number in the paper. It does **not** contain
the 7B/30B model weights, training checkpoints, or raw third-party videos;
those are large or licence-restricted and are regenerated or downloaded as
described below.

Start here:

```bash
python3 verify_results.py
```

This is dependency-free and reproduces all table numbers from the archived
records in a few seconds, without models, videos, or a GPU. It writes
`verify_report.md`.

---

## 1. What is in the package

| Path | Contents |
|---|---|
| `verify_results.py` | Re-derives every table number from `summary.json` / `records.jsonl`; writes `verify_report.md`. |
| `configs/<run>.json` | The exact `args` dictionary stored inside each checkpoint of a reported run (learning rate, steps, unfrozen layers, LoRA rank, seed, manifest, initialization). |
| `configs_clean/<run>.json` | Same, extracted from the corrected-prompt retrain checkpoints (`peft_lora_clean_*`), including the `init_ckpt` path. |
| `TABLE_MAP.md` | Table/cell → per-sample records → config → verifier mapping. |
| `replay_config.py` | Turns a `configs/<run>.json` back into a `train_m2.py` command. |
| `scripts/` | Data factories, training, evaluation, probing, bootstrap and figure scripts. |
| `src/` | Connector, LoRA, event-symbol and injection modules. |
| `data/*/manifest*.jsonl` | Row-level prompts, answers, episode labels, window indices and file names for every split. |
| `data/realcount_v1/` | REALCOUNT candidates, episodes, audit verdicts, the 18-clip evaluation manifest, the 145-window training manifest, and sequence-length measurements. |
| `results/eval_*/<run>/` | One `summary.json` plus one `records.jsonl` row per evaluated sample for every reported arm. |
| `results/eval_realcount/probes/` | Probe, boundary, head-sweep and detector metadata (the large feature caches are omitted). |
| `results/presence_head_v2.pt` | Released synthetic presence head v2 (81.6% slot accuracy). |
| `results/presence_head_real_v2.pt` | Released REALCOUNT presence head v2 (61.4% slot accuracy, deployed). |
| `results/*.md` | Bootstrap table, diagnosis report and final report backing the figures. |
| `figures/` | The four paper figures as shipped (regenerable with `scripts/paper_figs.py`). |
| `requirements.txt` | Versions used for the reported runs (Python 3.11). |
| `LICENSE`, `DATA_LICENSE.md` | MIT for code; CC BY 4.0 for manifests, labels and records. |

### Not included

- **Training checkpoints** (2.1 GB each, 19 runs). `configs/` and `scripts/`
  regenerate them; §7 lists the commands and expected wall-clock time.
- **Raw videos and clips.** VOT2018/2019-LT and TempCompass are third-party,
  research-use datasets and are not redistributed. The manifests name every
  sequence/frame window, and the factories rebuild the synthetic clips.
- **Feature caches** (`*.npz`, 0.3–1.0 GB). They are recomputed from clips by
  the training scripts.
- **The synthetic presence head v1** (`presence_head.pt`, used by the arm1
  "head" row). Its metric is archived in `probes/head_meta.json`; retrain it with
  `scripts/train_presence_head.py`.

---

## 2. Hardware and software

The reported runs used:

- One Apple M5 Pro workstation, 64 GB unified memory, macOS, PyTorch MPS
  backend. No GPU cluster.
- Python 3.11, `torch==2.14.0`, `torchvision==0.29.0`,
  `transformers==5.17.0`, `av==18.1.0` (see `requirements.txt`).
- `ffmpeg`/`ffprobe` on `PATH` (video export and probing).
- Qwen2.5-Omni-7B and VideoMAE-base checkpoints (downloaded separately).
- The 30B baseline used 4-bit MLX inference (`mlx-vlm`) on the same machine;
  the 30B fine-tuning replication was not run.

The training/evaluation scripts select `mps` explicitly. On CUDA or CPU,
replace the `"mps"` device strings in `scripts/train_m2.py` and
`scripts/eval_motion_qa.py`; the optimization recipe and all hyperparameters
are unchanged. This is the main portability caveat of the package.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Place the base models here (or pass --model/--videomae):
#   models/Qwen2.5-Omni-7B
#   models/videomae-base
```

`scripts/env.sh` is a minimal environment stub (HF cache only). The authors'
original file contained a machine-local CA bundle and is not shipped.

---

## 3. Data

### 3.1 VOT-LT (REALCOUNT source)

REALCOUNT is built from VOT2018-LT and VOT2019-LT. Download the annotations and
colour frames with the released downloader:

```bash
python3 scripts/download_votlt.py vot2018longterm vot2019longterm
```

This writes `data/votlt_raw/<sequence>/`. The 18 evaluation clips come from 11
sequences; the manifest records the sequence, 30 fps frame window, and episode
boundaries. Absence is the NaN ground-truth box, verified at frame level.

The audit is reproducible from `data/realcount_v1/candidates.jsonl`,
`manifest_eval_full60.jsonl`, `audit_verdicts.json` and the rejection taxonomy
in the paper (Appendix A). Raw contact sheets are not shipped (they contain
video frames).

### 3.2 TempCompass (synthetic backgrounds)

The synthetic `count_v4` / `v1x` clips place a rendered square over real-video
backgrounds from TempCompass:

- Repository: <https://github.com/llyx97/TempCompass>
- Download the processed videos into `data/tempcompass/videos`.

Build the background brick library and then the synthetic clips:

```bash
python3 scripts/make_transition_chain.py --out data/chain_m2 --n-chains 50 --seed 7
python3 scripts/make_count_v4.py
python3 scripts/make_count_v1x.py
```

The archived manifests are authoritative: the brick sampler depends on the
upstream video set and RNG state, so a fresh regeneration may not reproduce
clip-for-clip pixels. The paper's evaluation sets are released as manifests,
and the per-sample records identify every clip by name.

### 3.3 REALCOUNT training windows

```bash
python3 scripts/make_realcount_v1.py scan     # candidate enumeration
python3 scripts/make_realcount_v1.py export   # 18 evaluation clips
python3 scripts/make_realcount_train2.py gen  # 145 training windows + clips
```

Training windows exclude the evaluation spans (checked by frame interval, not
file name). The 75-window version and the expanded 145-window version are both
in `data/realcount_v1/` and `data/peft_mix/`.

---

## 4. Verify the paper (no model required)

```bash
python3 verify_results.py
```

The script checks:

- Tables 1–4 accuracies and the transfer row;
- Table 5 (paired symbol training) including the 18/18 timeline-invariance check;
- Table 6 controls on the repaired manifest (1-epoch, full-window, sequence-disjoint, no-symbol, shuffled, deployed-head);
- Appendix C control group 1: 3-epoch no-symbol (44.4%), shuffled symbols (55.6%),
  sequence-disjoint oracle (94.4%), 3-epoch head reader (66.7%) and cross-cells;
- Appendix D (head redesign, encoder adaptation, ft4 retraining);
- REALCOUNT composition (n=18; k=5/7/6; audit 18/78) and the 145-window set
  (k=28/65/52);
- localization recall/precision, boundary AUCs, detector slot accuracies;
- by-k cells and the "12/18 answers = two" prior-collapse check.

Expected output: `122/122 PASS` (the exact count may grow if checks are added;
the exit code is what matters).

---

## 5. Table → artifact map

All paths are relative to the package root. "Eval command" is the command that
produced the archived `records.jsonl`; replace `<ckpt>` with a checkpoint
trained via §7.

| Paper item | Archived run directory | Eval command |
|---|---|---|
| Table 1, prior checkpoint | `results/eval_count_v4/run11` | `eval_motion_qa.py --manifest data/count_v4/manifest_eval.jsonl --ckpt <run11> --out ...` |
| Table 1, no-fast-flow retrain | `results/eval_count_v4/t1` | same with `<t1>` |
| Table 1, 30B zero-shot | `results/eval_count_v4/base30b_plain` | `eval_omni30b_count_v4.py` (MLX) |
| Table 1, 30B expert-LoRA | `results/eval_count_v4/e2c_plain` | `eval_omni30b_count_v4.py --adapter ...` |
| Table 2, A-base | `results/eval_count_v4/abase` | `eval_motion_qa.py ... --ckpt <abase>` |
| Table 2, arm0 | `results/eval_count_v4/arm0` | same with `<arm0>` |
| Table 2, arm1 (head v1) | `results/eval_count_v4/arm1_head` | `... --event-symbols --presence-head <presence_head.pt>` |
| Table 2, arm2 oracle | `results/eval_count_v4/arm2_oracle` | `... --event-symbols-gt` |
| Table 2, arm2 head v2 | `results/eval_count_v4/arm2_headv2` | `... --event-symbols --presence-head results/presence_head_v2.pt` |
| Table 3, count rows | `results/eval_realcount/rzero_*`, `rsym_*cap50` | `eval_motion_qa.py --manifest data/realcount_v1/manifest_eval.jsonl --slot-cap 50 ...` |
| Table 3, probes | `results/eval_realcount/probes/probes.json`, `boundary_probe*.json` | `probe_realcount.py`, `probe_realcount_boundary.py`, `probe_boundary_ft.py` |
| Table 3, detector slot v1 | `results/eval_realcount/probes/head_meta.json` | metadata stored in `presence_head_real.pt`; v2 61.4% in `presence_head_real_v2.pt` |
| Table 4, LoRA/connector/loc/encoder | `results/eval_{count_v4,realcount}/...` | see the run directory name match |
| Table 5, 2×2 paired | zero-shot `rsym_*cap50`; trained `results/eval_realcount/clean_{head,oracle}_e1_{head,gt}` | `configs_clean/peft_lora_clean_{head,oracle}_e1.json`; `eval_p01_matrix.sh` |
| Table 6, corrected controls | `results/eval_realcount/clean_{oracle_e1_gt,oracle_e3_gt,seqdisj_e3_gt,seqdisj_e3_head,nosym_e3_nosym,shuf_e3_gt,head_e2_head,head_e2_gt}` and `results/eval_count_v4/clean_*` | `run_clean_prompt_retrain.sh`, `eval_motion_qa.py` |
| Appendix A/C, training-window audit and corrected manifests | `data/realcount_v1/{audit_train,manifest_train_expanded_fixed.jsonl,manifest_train_expanded_clean.jsonl,manifest_train_seqdisjoint_clean.jsonl,episode_repair_report.json}` | `audit_realcount_train.py`, `fix_realcount_train_episodes.py` |
| Appendix D, head v3 | `results/eval_realcount/p04_head_e2_v3*` | same 2-epoch recipe with each head |
| Appendix D, ft2/ft4 | `results/eval_realcount/p04_head_e2_ft{2,4}`, `p04_ft4_e2_final` | `eval_motion_qa.py ... --event-symbols --presence-head <ft head>` |
| Figures 1–4 | `results/eval_count_v4/*`, `results/bootstrap_ci.md`, `results/A_diag_report.md` | `python3 scripts/paper_figs.py` |

The exact REALCOUNT symbol-evaluation flags are:

```bash
# deployed head timelines, 50-slot cap (long real clips)
python3 scripts/eval_motion_qa.py \
  --manifest data/realcount_v1/manifest_eval.jsonl \
  --ckpt <reader> --out <out> \
  --event-symbols --presence-head results/presence_head_real_v2.pt --slot-cap 50

# oracle ground-truth timelines
python3 scripts/eval_motion_qa.py \
  --manifest data/realcount_v1/manifest_eval.jsonl \
  --ckpt <reader> --out <out> \
  --event-symbols-gt --slot-cap 50
```

For v4, drop `--slot-cap 50` and use `data/count_v4/manifest_eval.jsonl`.

---

## 6. Reproducing the diagnosis and repairs

### 6.1 Synthetic arms (Table 2)

Each arm is a separate 2,159-step (arm2/arm3: 2,939-step) training run from the
same predecessor. The archived configurations are exact:

```bash
python3 replay_config.py configs/abase_run.json --dry-run   # inspect the command
python3 replay_config.py configs/abase_run.json --out results/replay_abase
```

Repeat for `arm0_run.json`, `arm1_run.json`, `arm2_run.json`, `arm3_run.json`.
`arm2/arm3` use `data/tc_train/manifest_arm2_mix.jsonl` and 2,939 steps; the
others use 2,159. The predecessor checkpoint (`--init-ckpt`) is not shipped;
train it first or substitute another checkpoint with the same lineage.

### 6.2 Presence heads (Table 2, Table 3, Appendix D)

```bash
# synthetic head v2 (band pooling; released weights also provided)
python3 scripts/train_presence_head_v2.py --ckpt <predecessor> \
  --out results/presence_head_v2.pt

# REALCOUNT head v2 (1,000 windows; released weights also provided)
python3 scripts/train_presence_head_real_v2.py --out results/presence_head_real_v2.pt

# head v3 / v3b / TCN variants (Appendix D)
python3 scripts/train_presence_head_real_v3.py --sweep
python3 scripts/train_presence_head_real_v3tcn.py
python3 scripts/make_head_v3_cache.py
python3 scripts/train_head_v3b_ctx1_seeds.py
```

### 6.3 REALCOUNT adaptation (Tables 4–6, Appendix D)

```bash
# LoRA reader (P0-1 / P0-4); configs are exact
python3 replay_config.py configs/peft_lora_rsym_paired.json --out results/replay_paired
python3 replay_config.py configs/peft_lora_rsym_oracle_e3.json --out results/replay_oracle_e3

# evaluate all snapshots
bash scripts/eval_p04_curve.sh      # oracle arm
bash scripts/eval_p04b_curve.sh     # deployed-head arm
```

The packaged shell scripts substitute `python3` for the authors'
`.venv/bin/python3`; activate the environment first.

### 6.5 Control group 1 and training-window audit (Appendix C)

```bash
python3 scripts/fix_realcount_train_episodes.py    # repair 64/145 episode ends
python3 scripts/make_realcount_seqdisjoint.py      # 117 windows, 19 non-eval sequences
bash scripts/run_episode_fix_rerun.sh              # repaired oracle arms + evals
python3 scripts/audit_realcount_train.py           # 145-window GT audit + sheets
```

The four runs are also individually replayable from `configs/peft_lora_ctrl_*.json`.
They require the arm2 predecessor checkpoint, which is not shipped; the released
`records.jsonl` files already contain the reported predictions.

### 6.6 Localization, CoT, 30B

```bash
python3 scripts/eval_count_loc.py --ckpt <arm0> --out <out>
python3 scripts/eval_realcount_loc.py --ckpt <loc reader> --out <out>
python3 scripts/eval_realcount_cot.py --ckpt <arm2> --out <out>
python3 scripts/eval_realcount_30b.py          # requires mlx-vlm and 4-bit weights
```

---

## 7. Expected cost of full retraining

| Run | Steps | Wall-clock (M5 Pro, 64 GB) |
|---|---|---|
| A-base / arm0 / arm1 | 2,159 | 8–10 h each |
| arm2 / arm3 | 2,939 | 11–12 h each |
| REALCOUNT LoRA (1 epoch) | 145 | ~25–40 min each |
| P0-4 fixed oracle (3 epochs, 145 win) | 435 | ~4 h |
| P0-4 fixed oracle (1 epoch) | 145 | ~1.5 h |
| P0-4b head reader (2 epochs) | 290 | ~2–3 h |
| Presence head v2 (cached features) | 2,000 | minutes |
| Presence head fine-tune (K=2/4) | 600–800 | 1–2 h each |

These are the times observed for the reported runs, not a guarantee.

---

## 8. Known caveats and negative results

The package deliberately ships the negative results too:

- The 1-epoch paired-symbol bench (Table 5) is at chance; the 3-epoch controls
  (Table 6) show the null is budget-limited.
- The training-window audit found and repaired 64/145 episode ends that were
  written to the clip end. Oracle arms were retrained on the repaired manifest;
  the old 100% learning-curve records are retained only as provenance and are
  not used by the paper. See `docs/TRAINING_WINDOW_AUDIT.md`.
- 43/145 training windows carry `uncertain=true`; `following` is mislabeled
  (prompt says cyclist, target is a car) and `f1` is first-person. The author
  must review these before the camera-ready version.
- The head v3 / encoder-adaptation / ft4 attempts (Appendix D) do not close the
  oracle gap. Their records and scripts are included so the claim can be
  checked.
- The blank-video control is **not** part of the paper: it was discarded after
  an out-of-distribution failure of the control itself. No blank-video numbers
  are reported.
- Main arms are single-seed runs; see the checklist in the paper repository.
- The 58.0% detector row is the first REALCOUNT-trained head, whose slot
  accuracy is stored in `presence_head_real.pt` metadata (reproduced in
  `probes/head_meta.json`); the improved v2 head (61.4%) has a full sweep JSON.
  The v1 weights are not shipped.

---

## 9. Licences

- **Code:** MIT (`LICENSE`).
- **Manifests, labels, audit verdicts, per-sample records:** CC BY 4.0
  (`DATA_LICENSE.md`).
- **VOT2018/2019-LT, TempCompass:** governed by their own research-use terms;
  no raw frames are redistributed here.
- **Qwen2.5-Omni, VideoMAE:** governed by their upstream licences.

This repository is archived on Zenodo via the GitHub release webhook. Version
DOI: [10.5281/zenodo.25562596](https://doi.org/10.5281/zenodo.25562596).
