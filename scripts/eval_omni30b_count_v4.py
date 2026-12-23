#!/usr/bin/env python3
"""30B × v4 计数评测（A 修复链跨规模复刻，2026-10-13）。

manifest 为 make_30b_a_mix.py 烘焙版（prompt 已含可选符号时间线），
answer 为选项字母。--adapter 选配专家 LoRA（E2c / 新训臂）。
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CD / "scripts"))
LETTER = re.compile(r"\b([A-Ea-e])\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.sample_utils import make_sampler

    model, processor = load(sorted(Path.home().glob(
        ".cache/huggingface/hub/models--mlx-community--Qwen3-Omni-30B-A3B-Instruct-4bit"
        "/snapshots/*/"))[-1])
    sampler = make_sampler(temp=0.0)
    if args.adapter:
        from train_omni_mlx import apply_expert_lora
        model.freeze()
        n_swap, n_params = apply_expert_lora(model, rank=8)
        ad = mx.load(Path(args.adapter) / "adapter.safetensors")

        def set_flat(obj, path, value):
            parts = path.split(".")
            for p in parts[:-1]:
                obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
            setattr(obj, parts[-1], value)

        for k, v in ad.items():
            set_flat(model, k, v.astype(mx.float16))
        print(f"[评测] 适配器已装 {len(ad)}/{n_swap} ← {args.adapter}")

    rows = [json.loads(l) for l in open(args.manifest)]
    recs_path = out / "records.jsonl"
    done = set()
    if recs_path.exists():
        for l in recs_path.open():
            try:
                done.add(json.loads(l)["file"])
            except Exception:
                pass
    with recs_path.open("a") as f:
        for i, r in enumerate(rows):
            if r["file"] in done:
                continue
            msg = [{"role": "user", "content": [
                {"type": "video"}, {"type": "text", "text": r["prompt"]}]}]
            text = processor.apply_chat_template(msg, add_generation_prompt=True,
                                                 tokenize=False)
            try:
                resp = generate(model, processor, prompt=text,
                                video=[str(CD / "data" / r["file"])],
                                fps=args.fps, max_tokens=24,
                                sampler=sampler).text.split("\nHuman")[0].strip()
            except Exception as e:
                print(f"[跳过] {r['file']}: {e}", flush=True)
                continue
            m = LETTER.search(resp)
            pred = m.group(1).upper() if m else None
            f.write(json.dumps({"file": r["file"], "gold": r["answer"],
                                "pred": pred, "raw": resp[:40]}, ensure_ascii=False) + "\n")
            print(f"[{i+1}/{len(rows)}] gold={r['answer']} pred={pred} {resp[:20]!r}",
                  flush=True)

    recs = [json.loads(l) for l in recs_path.open()]
    man = {json.loads(l)["file"]: json.loads(l)
           for l in open(CD / "data/count_v4/manifest_eval.jsonl")}
    by = defaultdict(lambda: [0, 0])
    for r in recs:
        kind = man.get(r["file"], {}).get("kind", "?")
        by[kind][1] += 1
        by[kind][0] += (r["pred"] == r["gold"])
    summ = {k: {"acc": round(v[0] / max(1, v[1]), 3), "n": v[1]}
            for k, v in sorted(by.items())}
    summ["overall"] = round(sum(v[0] for v in by.values())
                            / max(1, sum(v[1] for v in by.values())), 3)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2))
    print("=====", summ)


if __name__ == "__main__":
    main()
