#!/usr/bin/env python3
"""Phase 1: single held-out TEST evaluation of the trained CEFR model.

Modes:
  word_only  — target+POS only, no sentence (direct comparison vs frequency baseline)
  context    — target+POS + quoted target in sentence (product mode)
Appends the results to data/reports/phase0_report.json.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cefr_common import TextDataset, evaluate, load_jsonl, make_loader

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORT = ROOT / "data" / "reports" / "phase0_report.json"
MODEL_DIR = ROOT / "models" / "cefr-distilroberta"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    print(f"loaded {MODEL_DIR.name} on {device}")

    test_ctx_recs = load_jsonl(PROC / "contexts_test.jsonl")
    test_rows = [r for r in load_jsonl(PROC / "dataset_all.jsonl") if r["split"] == "test"]
    test_word_recs = [{**r, "context": None} for r in test_rows]

    results = {}
    preds = {}
    for mode, recs in (("context", test_ctx_recs), ("word_only", test_word_recs)):
        ds = TextDataset(recs, tokenizer)
        loader = make_loader(ds, 64, tokenizer.pad_token_id, shuffle=False)
        t0 = time.time()
        metrics, gold, pred = evaluate(model, loader, device)
        metrics["examples"] = len(ds)
        metrics["seconds"] = round(time.time() - t0, 2)
        results[mode] = metrics
        preds[mode] = {"gold": gold, "pred": pred}
        print(f"{mode:<10} n={metrics['n']:<5} acc={metrics['accuracy']:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f} within1={metrics['within_one_level_accuracy']:.4f} "
              f"({metrics['seconds']}s)")

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    baseline = report["frequency_baseline"]["results"]["test"]
    tl = json.loads((ROOT / "logs" / "training_log.json").read_text(encoding="utf-8"))

    word = results["word_only"]
    report["neural_model"] = {
        "architecture": "distilroberta-base + 6-class head (82.1M params)",
        "training": {k: tl[k] for k in ("batch", "epochs", "lr", "warmup", "weight_decay",
                                        "seed", "max_len", "selection", "best")},
        "train_examples": 44351,
        "dev": {"context": tl["log"][tl["best"]["epoch"] - 1]["dev_context"],
                "word_only": tl["log"][tl["best"]["epoch"] - 1]["dev_word_only"]},
        "test": results,
        "vs_frequency_baseline": {
            "word_only_accuracy_delta": round(word["accuracy"] - baseline["accuracy"], 4),
            "word_only_macro_f1_delta": round(word["macro_f1"] - baseline["macro_f1"], 4),
            "baseline_accuracy": baseline["accuracy"],
            "baseline_macro_f1": baseline["macro_f1"],
            "comparison_note": "same test split, same label set; baseline = frequency "
                               "bands (rank heuristic, dev-calibrated); neural word_only "
                               "mode never sees the sentence — fair like-for-like",
        },
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nvs baseline (test): baseline acc={baseline['accuracy']} f1={baseline['macro_f1']} "
          f"-> neural word-only acc={word['accuracy']} f1={word['macro_f1']} "
          f"(delta {report['neural_model']['vs_frequency_baseline']['word_only_accuracy_delta']:+.4f} / "
          f"{report['neural_model']['vs_frequency_baseline']['word_only_macro_f1_delta']:+.4f})")
    print(f"appended neural_model -> {REPORT}")


if __name__ == "__main__":
    main()
