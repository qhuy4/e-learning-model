import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEV_FILE = "grammar/data/processed/dev.jsonl"
GOLD_M2 = "grammar/data/processed/dev_gold_aligned.m2"
PROMPT = "Correct grammatical errors in the following sentence: "


def load_data(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def find_checkpoints(model_dir: Path):
    checkpoints = []
    for child in model_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            if (child / "model.safetensors").exists():
                step = int(child.name.split("-")[1])
                checkpoints.append((step, child))
    checkpoints.sort()
    return checkpoints


def predict_dev(model_path: Path, orig_file: Path, pred_file: Path, batch_size: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    data = load_data(DEV_FILE)
    sources = [item["source"] for item in data]

    all_preds = []

    with torch.no_grad():
        for start in range(0, len(sources), batch_size):
            batch = sources[start:start + batch_size]
            inputs = tokenizer(
                [PROMPT + s for s in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(device)

            outputs = model.generate(
                **inputs,
                max_length=128,
                num_beams=4,
            )

            preds = tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )
            all_preds.extend(preds)

            done = start + len(batch)
            if done % 512 < batch_size:
                print(f"  {done}/{len(sources)}", flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    with open(orig_file, "w", encoding="utf-8") as f_orig, \
         open(pred_file, "w", encoding="utf-8") as f_pred:
        for src, pred in zip(sources, all_preds):
            f_orig.write(src.strip() + "\n")
            f_pred.write(pred.strip() + "\n")


def run_errant(orig_file: Path, pred_file: Path, hyp_m2: Path, exe_dir: Path):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    subprocess.run(
        [
            str(exe_dir / "errant_parallel.exe"),
            "-orig", str(orig_file),
            "-cor", str(pred_file),
            "-out", str(hyp_m2),
            "-tok",
        ],
        check=True,
        env=env,
    )


def parse_f05(hyp_m2: Path, exe_dir: Path):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    result = subprocess.run(
        [
            str(exe_dir / "errant_compare.exe"),
            "-hyp", str(hyp_m2),
            "-ref", GOLD_M2,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    lines = result.stdout.splitlines()
    parsed = None
    for i, line in enumerate(lines):
        if line.strip().startswith("TP") and "F0.5" in line:
            for j in range(i + 1, len(lines)):
                parts = lines[j].split()
                if len(parts) == 6 and all(
                    re.fullmatch(r"\d+(\.\d+)?", p) for p in parts
                ):
                    parsed = parts
                    break
            break

    if parsed is None:
        raise ValueError(f"Cannot parse errant_compare output:\n{result.stdout}")

    tp, fp, fn, prec, rec, f05 = parsed
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": float(prec), "recall": float(rec), "f05": float(f05),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dirs", nargs="+", help="Model dirs containing checkpoint-*")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--work-dir", default="grammar/evaluation/f05_selection")
    args = parser.parse_args()

    exe_dir = Path(sys.executable).parent
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    summary_path = work / "summary.json"
    results = []
    if summary_path.exists():
        results = json.loads(summary_path.read_text(encoding="utf-8"))
    done = {(r["model"], r["checkpoint"]) for r in results}

    targets = []
    for md in args.model_dirs:
        model_dir = Path(md)
        if not model_dir.exists():
            raise FileNotFoundError(model_dir)
        ckpts = find_checkpoints(model_dir)
        if not ckpts:
            targets.append((model_dir.name, "final", model_dir))
        for step, ckpt in ckpts:
            targets.append((model_dir.name, ckpt.name, ckpt))

    print(f"Total targets: {len(targets)}, already done: {len(done)}")

    for model_name, ckpt_name, ckpt in targets:
        if (model_name, ckpt_name) in done:
            print(f"SKIP {model_name}/{ckpt_name} (cached)")
            continue

        print(f"\n=== {model_name} / {ckpt_name} ===", flush=True)

        tag = f"{model_name}_{ckpt_name}"
        orig_file = work / f"{tag}.orig.txt"
        pred_file = work / f"{tag}.pred.txt"
        hyp_m2 = work / f"{tag}.m2"

        print("Generating...", flush=True)
        predict_dev(ckpt, orig_file, pred_file, args.batch_size)

        print("errant_parallel...", flush=True)
        run_errant(orig_file, pred_file, hyp_m2, exe_dir)

        print("errant_compare...", flush=True)
        metrics = parse_f05(hyp_m2, exe_dir)
        metrics.update({"model": model_name, "checkpoint": ckpt_name})
        results.append(metrics)

        summary_path.write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )

        print(
            f"RESULT {model_name}/{ckpt_name}: "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F0.5={metrics['f05']:.4f}"
        )

    results.sort(key=lambda r: r["f05"], reverse=True)

    print("\n=== Ranking (all) ===")
    for i, r in enumerate(results, 1):
        print(
            f"{i:2d}. {r['model']}/{r['checkpoint']:<18} "
            f"P={r['precision']:.4f} R={r['recall']:.4f} F0.5={r['f05']:.4f}"
        )

    if results:
        best = results[0]
        print(f"\nBEST: {best['model']}/{best['checkpoint']} F0.5={best['f05']:.4f}")


if __name__ == "__main__":
    main()
