"""Sweep conservative-gating thresholds on DEV to maximize F0.5.

Generates predictions + confidences once, then sweeps
(min_confidence, max_change_ratio) and scores each combo with ERRANT.
The chosen thresholds are frozen before the single test evaluation.
"""
import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent / "production"))
from app.changes import diff_words, reconstruct_from_diff  # noqa: E402

PROMPT = "Correct grammatical errors in the following sentence: "
DEV = "grammar/data/processed/dev.jsonl"
GOLD = "grammar/data/processed/dev_gold_aligned.m2"


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def generate_with_confidence(model_path, data, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.to(device).eval()

    results = []
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            inputs = tokenizer(
                [PROMPT + d["source"] for d in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True,
            )
            seqs = outputs.sequences
            preds = tokenizer.batch_decode(seqs, skip_special_tokens=True)

            for row, seq, pred in zip(batch, seqs, preds):
                n_prompt = inputs["input_ids"].shape[1]
                confs = []
                gen_ids = seq[n_prompt:]
                for scores, tid in zip(outputs.scores, gen_ids):
                    if tid == tokenizer.pad_token_id:
                        break
                    probs = torch.softmax(scores[0], dim=-1)
                    confs.append(float(probs[tid]))
                    if tid == tokenizer.eos_token_id:
                        break
                conf = sum(confs) / len(confs) if confs else 1.0
                results.append({
                    "source": row["source"],
                    "target": row["target"],
                    "prediction": pred,
                    "confidence": conf,
                })
            if (i // batch_size) % 10 == 0:
                print(f"  {i + len(batch)}/{len(data)}", flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def gate(source, prediction, confidence, min_conf, max_ratio):
    """Apply the exact production gating logic from app.model.gate_changes."""
    from app.config import settings
    from app.model import gate_changes

    settings.min_confidence = min_conf
    settings.max_change_ratio = max_ratio

    diff = diff_words(source, prediction)
    accept, reason, diff = gate_changes(
        source, prediction, diff, confidence
    )
    if accept and len(diff.rejected) == 0:
        corrected = prediction
    elif accept:
        corrected = reconstruct_from_diff(source, diff)
    else:
        corrected = source
    return corrected, reason


def errant_score(pred_file: Path, work: Path, tag: str):
    env = {**os.environ, "PYTHONUTF8": "1"}
    exe = Path(sys.executable).parent
    hyp = work / f"{tag}.m2"
    subprocess.run(
        [str(exe / "errant_parallel.exe"), "-orig", str(work / "orig.txt"),
         "-cor", str(pred_file), "-out", str(hyp), "-tok"],
        check=True, env=env,
    )
    r = subprocess.run(
        [str(exe / "errant_compare.exe"), "-hyp", str(hyp), "-ref", GOLD],
        check=True, capture_output=True, text=True, env=env,
    )
    lines = r.stdout.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("TP") and "F0.5" in line:
            for j in range(i + 1, len(lines)):
                parts = lines[j].split()
                if len(parts) == 6 and all(
                    re.fullmatch(r"\d+(\.\d+)?", p) for p in parts
                ):
                    tp, fp, fn, p, rec, f = parts
                    return {
                        "tp": int(tp), "fp": int(fp), "fn": int(fn),
                        "precision": float(p), "recall": float(rec),
                        "f05": float(f),
                    }
    raise ValueError(r.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--min-confs", default="0.4,0.5,0.6,0.7,0.8,0.9,0.0"
    )
    parser.add_argument(
        "--max-ratios", default="0.2,0.3,0.4,0.5,1.0"
    )
    parser.add_argument("--out", default="grammar/production/gating_sweep.json")
    args = parser.parse_args()

    data = load_jsonl(DEV)
    print(f"Dev rows: {len(data)}")

    cache = Path("grammar/production/.gating_cache_{}.json".format(
        Path(args.model).name + "_" + Path(args.model).parent.name
    ))
    if cache.exists():
        print("Loading cached generations...")
        results = json.loads(cache.read_text(encoding="utf-8"))
    else:
        print("Generating with confidences...")
        results = generate_with_confidence(args.model, data)
        cache.write_text(json.dumps(results), encoding="utf-8")

    work = Path("grammar/production/.gating_work")
    work.mkdir(exist_ok=True)
    (work / "orig.txt").write_text(
        "\n".join(r["source"].strip() for r in results) + "\n",
        encoding="utf-8",
    )

    # baseline: raw model output (no gating)
    (work / "baseline.txt").write_text(
        "\n".join(r["prediction"].strip() for r in results) + "\n",
        encoding="utf-8",
    )
    print("Baseline (no gating)...")
    baseline = errant_score(work / "baseline.txt", work, "baseline")
    print(f"  baseline: {baseline}")

    grid = []
    min_confs = [float(x) for x in args.min_confs.split(",")]
    max_ratios = [float(x) for x in args.max_ratios.split(",")]

    for min_conf, max_ratio in itertools.product(min_confs, max_ratios):
        gated = []
        reasons = {}
        for r in results:
            corrected, reason = gate(
                r["source"], r["prediction"], r["confidence"],
                min_conf, max_ratio,
            )
            reasons[reason] = reasons.get(reason, 0) + 1
            gated.append(corrected)

        tag = f"g_{min_conf}_{max_ratio}".replace(".", "p")
        pred_file = work / f"{tag}.txt"
        pred_file.write_text(
            "\n".join(c.strip() for c in gated) + "\n", encoding="utf-8"
        )
        try:
            m = errant_score(pred_file, work, tag)
        except Exception as e:  # noqa: BLE001
            print(f"  min_conf={min_conf} max_ratio={max_ratio}: FAILED {e}")
            continue
        entry = {
            "min_confidence": min_conf,
            "max_change_ratio": max_ratio,
            **m,
            "reasons": reasons,
        }
        grid.append(entry)
        print(
            f"  min_conf={min_conf} max_ratio={max_ratio}: "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F0.5={m['f05']:.4f}"
        )

    grid.sort(key=lambda x: x["f05"], reverse=True)

    out = {
        "model": args.model,
        "baseline": baseline,
        "grid": grid,
        "best": grid[0] if grid else None,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Top 5 ===")
    for g in grid[:5]:
        print(
            f"min_conf={g['min_confidence']} "
            f"max_ratio={g['max_change_ratio']}: "
            f"P={g['precision']:.4f} R={g['recall']:.4f} "
            f"F0.5={g['f05']:.4f}"
        )
    print(f"\nBaseline F0.5={baseline['f05']:.4f}")
    if grid:
        b = grid[0]
        print(
            f"Best gated F0.5={b['f05']:.4f} "
            f"(min_conf={b['min_confidence']}, "
            f"max_ratio={b['max_change_ratio']})"
        )
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
