#!/usr/bin/env python3
"""Phase 0 Day 2: frequency-band heuristic baseline for CEFR prediction.

Heuristic (rank of lemma in Google Web 1T unigram counts, norvig count_1w.txt):
  base cutoffs 1,000 / 2,000 / 4,000 / 8,000 / 16,000 map to A1..C1;
  a single scale factor s is calibrated ON DEV ONLY (macro-F1), then frozen
  and applied to the held-out test split.  > cutoff5 or OOV -> C2.

Multi-word / hyphenated lemmas: use the RAREST member (max rank) — a phrase is
at least as hard as its hardest word. Unresolvable -> C2 (OOV).

Appends results to phase0_report.json.
"""
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "data" / "reports"

LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
BASE_CUTOFFS = [1000, 2000, 4000, 8000, 16000]
BAND_LEVELS = ["A1", "A2", "B1", "B2", "C1"]
SCALE_CANDIDATES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]


def load_ranks(path: Path):
    ranks = {}
    pairs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            word, count = parts
            try:
                pairs.append((word.lower(), int(count)))
            except ValueError:
                continue
    pairs.sort(key=lambda x: -x[1])
    for i, (word, _) in enumerate(pairs, start=1):
        if word not in ranks:  # keep first (most frequent) occurrence
            ranks[word] = i
    return ranks


def rank_to_level(rank, cutoffs):
    for cutoff, level in zip(cutoffs, BAND_LEVELS):
        if rank <= cutoff:
            return level
    return "C2"


def predict(lemma: str, ranks, cutoffs):
    key = lemma.lower()
    if key in ranks:
        return rank_to_level(ranks[key], cutoffs), "single"
    members = [m for m in re.split(r"[\s\-/]+", key) if m]
    member_ranks = [ranks[m] for m in members if m in ranks]
    if member_ranks and len(member_ranks) == len(members):
        return rank_to_level(max(member_ranks), cutoffs), "phrase"
    return "C2", "oov"


def macro_f1(gold, pred):
    f1s = []
    for label in LEVELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s)


def evaluate(recs, ranks, cutoffs):
    gold, pred, modes = [], [], []
    for r in recs:
        p, mode = predict(r["lemma"], ranks, cutoffs)
        gold.append(r["cefr"])
        pred.append(p)
        modes.append(mode)
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    per_class = {}
    for label in LEVELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[label] = {"precision": round(prec, 4), "recall": round(rec, 4),
                            "f1": round(f1, 4), "support": sum(1 for g in gold if g == label)}
    within1 = sum(1 for g, p in zip(gold, pred)
                  if abs(LEVELS.index(g) - LEVELS.index(p)) <= 1) / len(gold)
    conf = {g: Counter() for g in LEVELS}
    for g, p in zip(gold, pred):
        conf[g][p] += 1
    return {
        "n": len(gold),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1(gold, pred), 4),
        "within_one_level_accuracy": round(within1, 4),
        "lookup_mode": dict(Counter(modes)),
        "per_class": per_class,
        "confusion_gold_rows": {g: {p: conf[g][p] for p in LEVELS} for g in LEVELS},
    }


def load_split(name: str):
    path = PROC / "dataset_all.jsonl" if name == "all" else PROC / f"{name}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ranks = load_ranks(RAW / "count_1w.txt")
    print(f"frequency list loaded  : {len(ranks)} unique tokens")

    dev_recs = load_split("dev")

    # ---- calibrate band scale on DEV only (macro-F1; tie -> accuracy) ----
    best = None
    dev_grid = []
    for s in SCALE_CANDIDATES:
        cutoffs = [int(c * s) for c in BASE_CUTOFFS]
        m = evaluate(dev_recs, ranks, cutoffs)
        key = (m["macro_f1"], m["accuracy"])
        dev_grid.append({"scale": s, "cutoffs": cutoffs,
                         "dev_macro_f1": m["macro_f1"], "dev_accuracy": m["accuracy"]})
        if best is None or key > best[0]:
            best = (key, s, cutoffs)
    _, scale, cutoffs = best
    print(f"band scale calibrated  : s={scale} cutoffs={cutoffs} "
          f"(dev macro_f1={best[0][0]}, acc={best[0][1]})")

    report_path = REPORTS / "phase0_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    results = {name: evaluate(load_split(name), ranks, cutoffs)
               for name in ("test", "dev", "train", "all")}

    report["frequency_baseline"] = {
        "description": "rank-based frequency heuristic; NOT a learned model; "
                       "this is the number the trained neural model must beat",
        "frequency_source": "Google Web Trillion Word Corpus unigram counts "
                            "(norvig.com/ngrams/count_1w.txt)",
        "band_map": {f"{int(c * scale) + 1 if i else 1}-{int(c * scale)}": BAND_LEVELS[i]
                     for i, c in enumerate(BASE_CUTOFFS)},
        "last_band": f"rank > {cutoffs[-1]} or OOV -> C2",
        "calibration": {
            "method": "single scale factor on base cutoffs 1000/2000/4000/8000/16000; "
                      "selected on DEV macro-F1 only; test evaluated once with frozen bands",
            "chosen_scale": scale,
            "chosen_cutoffs": cutoffs,
            "dev_grid": dev_grid,
        },
        "phrase_rule": "max (rarest) member rank; unresolvable -> C2",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== frequency heuristic baseline ===")
    for split in ("test", "dev", "train", "all"):
        r = results[split]
        print(f"{split:<6} n={r['n']:<6} acc={r['accuracy']:.4f}  macro_f1={r['macro_f1']:.4f}  "
              f"within1={r['within_one_level_accuracy']:.4f}  lookup={r['lookup_mode']}")
    print(f"\nper-class F1 (test): " +
          ", ".join(f"{l}={results['test']['per_class'][l]['f1']:.3f}"
                    for l in LEVELS))
    print(f"appended to {report_path}")


if __name__ == "__main__":
    main()
