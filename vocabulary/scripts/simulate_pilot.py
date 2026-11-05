#!/usr/bin/env python3
"""Phase 3: synthetic pilot (n=50) to validate the Rasch calibration pipeline.

Generates responses with KNOWN true difficulties/abilities, fits the real
calibration CLI, and reports recovery metrics:
  - r(true b, estimated b) per item
  - r(true theta, estimated theta) per person
  - band recovery: band(est theta, est cuts) vs band(true theta, true cuts)

Writes data/pilot/responses_synth.jsonl + data/processed/rasch_calibration_synth.json
(default service paths are NOT touched; real pilot overwrites the default path).
"""
import json
import math
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "service"))

from rasch import band_from_theta, make_cuts, _sigmoid  # noqa: E402

BANDS = ["A1", "A2", "B1", "B2", "C1", "C2"]
N_STUDENTS = 50
SEED = 42
RESP_OUT = ROOT / "data" / "pilot" / "responses_synth.jsonl"
CAL_OUT = ROOT / "data" / "processed" / "rasch_calibration_synth.json"


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")


def main():
    rng = random.Random(SEED)
    bank = json.loads((ROOT / "data" / "processed" / "item_bank.json")
                      .read_text(encoding="utf-8"))
    items = {it["item_id"]: it for it in bank["items"]}
    by_band = {b: [it for it in bank["items"] if it["cefr"] == b] for b in BANDS}

    true_b = {iid: (BANDS.index(it["cefr"]) - 2.5) * 1.5 + rng.gauss(0, 0.5)
              for iid, it in items.items()}
    true_band_means = {}
    for b in BANDS:
        vals = [true_b[iid] for iid, it in items.items() if it["cefr"] == b]
        true_band_means[b] = sum(vals) / len(vals)
    true_cuts, mono = make_cuts(true_band_means)
    assert mono, "true cuts not monotonic — fix generator"

    RESP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with RESP_OUT.open("w", encoding="utf-8") as f:
        for k in range(N_STUDENTS):
            student = f"synth-{k + 1:03d}"
            theta = max(-4.0, min(4.0, rng.gauss(0, 1.25)))
            form_seed = rng.randrange(10**9)
            frng = random.Random(form_seed)
            chosen = []
            for b in BANDS:
                chosen.extend(frng.sample(by_band[b], 5))
            frng.shuffle(chosen)
            rows, correct_n = [], 0
            for it in chosen:
                p = _sigmoid(theta - true_b[it["item_id"]])
                correct = 1 if rng.random() < p else 0
                correct_n += correct
                rows.append({"item_id": it["item_id"], "cefr": it["cefr"],
                             "answer_given": it["answer"] if correct else "-",
                             "correct": bool(correct)})
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "student": student, "form_seed": form_seed,
                "raw_score": correct_n, "total": 30,
                "true_theta": round(theta, 4),
                "items": rows, "synthetic": True,
            }) + "\n")
    print(f"wrote {N_STUDENTS} synthetic respondents -> {RESP_OUT.name}")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "calibrate_rasch.py"),
         "--responses", str(RESP_OUT), "--out", str(CAL_OUT),
         "--data-kind", "synthetic-test"],
        capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr.strip())
        sys.exit("calibration failed")

    cal = json.loads(CAL_OUT.read_text(encoding="utf-8"))
    b_est = {iid: p["b"] for iid, p in cal["items"].items()}
    scored = [iid for iid in b_est if cal["items"][iid]["n"] > 0]
    r_b = pearson([true_b[i] for i in scored], [b_est[i] for i in scored])

    true_thetas = {}
    with RESP_OUT.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            true_thetas[row["student"]] = row["true_theta"]

    est_pairs, true_pairs = [], []
    band_ok = band_ok1 = band_total = 0
    for st, p in cal["persons"].items():
        tt = true_thetas[st]
        est_pairs.append(p["theta"])
        true_pairs.append(tt)
        band_total += 1
        eb = band_from_theta(p["theta"], cal["cuts"])
        tb = band_from_theta(tt, true_cuts)
        if eb == tb:
            band_ok += 1
        if abs(BANDS.index(eb) - BANDS.index(tb)) <= 1:
            band_ok1 += 1
    r_theta = pearson(true_pairs, est_pairs)

    print("\n=== recovery metrics ===")
    print(f"items scored       : {len(scored)}/{len(b_est)}")
    print(f"r(true b, est b)   : {r_b:.4f}")
    print(f"r(true th, est th) : {r_theta:.4f}")
    print(f"band recovery      : {band_ok}/{band_total} ({band_ok / band_total:.1%})"
          f" exact, {band_ok1}/{band_total} ({band_ok1 / band_total:.1%}) within 1 band")
    print(f"est cuts           : {cal['cuts']}")
    print(f"true cuts          : {true_cuts}")
    ok = cal["valid"] and r_b > 0.8 and r_theta > 0.8
    print(f"\n{'PASS' if ok else 'FAIL'} (thresholds: valid & r>0.8)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
