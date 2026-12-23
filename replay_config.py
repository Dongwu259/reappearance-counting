#!/usr/bin/env python3
"""Replay one archived training run from configs/<run>.json.

The JSON files were extracted from the `args` dictionary stored inside each
released-run checkpoint, so they record the exact flags used for the reported
runs (learning rates, steps, unfrozen layers, LoRA rank, seed, manifest).

Example:
    python3 replay_config.py configs/abase_run.json --out results/replay_abase

Notes:
- The script writes to a new output directory by default, so it cannot overwrite
  an archived run. Use --out to choose another directory.
- `--init-ckpt` in the config points to the predecessor checkpoint used in the
  paper. Those checkpoints are not shipped; train the predecessor first and pass
  `--init-ckpt <path>` on the command line.
- The training entry point currently selects Apple's MPS backend explicitly.
  On CUDA/CPU, edit the device strings in scripts/train_m2.py and
  scripts/eval_motion_qa.py; the optimization recipe is unchanged.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="configs/<run>.json")
    ap.add_argument("--out", default=None, help="output directory (default: results/replay_<run>)")
    ap.add_argument("--init-ckpt", default=None, help="override the predecessor checkpoint")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    run = cfg.get("run", Path(args.config).stem)
    recorded = cfg["recorded_args"]
    out = args.out or f"results/replay_{run}"

    cmd = [sys.executable, str(ROOT / "scripts/train_m2.py")]
    for key, value in recorded.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if key == "out":
            cmd += [flag, out]
        elif key == "init_ckpt" and args.init_ckpt is not None:
            cmd += [flag, args.init_ckpt]
        elif isinstance(value, bool):
            cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            cmd += [flag] + [str(v) for v in value]
        else:
            cmd += [flag, str(value)]

    print(" ".join(cmd))
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
