#!/usr/bin/env python3
"""Phase 3: fit Rasch (1PL) calibration from pilot responses.

Reads  data/pilot/responses.jsonl  (one JSON line per completed form),
fits joint-MLE Rasch, computes CEFR cuts as midpoints between adjacent-band
mean item difficulties, writes  data/processed/rasch_calibration.json.

Gate: refuses to calibrate with fewer than --min-n respondents (service keeps
the uncalibrated band heuristic until then).
"""
import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "service"))

from rasch import fit_jmle, make_cuts  # noqa: E402

BANDS = ["A1", "A2", "B1", "B2", "C1", "C2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", default=ROOT / "data" / "pilot" / "responses.jsonl")
    ap.add_argument("--out", default=ROOT / "data" / "processed" / "rasch_calibration.json")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--data-kind", default="pilot",
                    help="label stored in output (e.g. pilot, synthetic-test)")
    args = ap.parse_args()

    responses = Path(args.responses)
    if not responses.exists():
        sys.exit(f"no responses file at {responses}")

    obs_raw = []
    students = []
    seen_students = set()
    skipped = 0
    with responses.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                st = row["student"]
                items = row["items"]
            except (json.JSONDecodeError, KeyError):
                skipped += 1
                continue
            if st not in seen_students:
                seen_students.add(st)
                students.append(st)
            for it in items:
                obs_raw.append((st, it["item_id"], 1 if it["correct"] else 0))

    if len(students) < args.min_n:
        sys.exit(f"REFUSING calibration: {len(students)} respondents "
                 f"< min-n {args.min_n}. Service keeps the uncalibrated "
                 f"band heuristic until the pilot reaches {args.min_n}.")

    item_ids = sorted({i for _, i, _ in obs_raw})
    p_idx = {s: k for k, s in enumerate(students)}
    i_idx = {i: k for k, i in enumerate(item_ids)}
    obs = [(p_idx[s], i_idx[i], x) for s, i, x in obs_raw]

    item_params, person_params, info = fit_jmle(obs, students, item_ids)
    print(f"fit: {len(students)} persons x {len(item_ids)} items | "
          f"iters={info['iterations']} converged={info['converged']}")

    # band mean difficulties (from items with data) + priors for unsampled items
    bank = json.loads((ROOT / "data" / "processed" / "item_bank.json")
                      .read_text(encoding="utf-8"))
    bank_band = {it["item_id"]: it["cefr"] for it in bank["items"]}

    by_band = defaultdict(list)
    for iid, p in item_params.items():
        if p["n"] > 0:
            by_band[bank_band[iid]].append(p["b"])
    band_mean = {b: (sum(v) / len(v) if v else None) for b, v in by_band.items()}
    if any(band_mean.get(b) is None for b in BANDS):
        sys.exit(f"REFUSING calibration: band(s) with no responses: "
                 f"{[b for b in BANDS if band_mean.get(b) is None]}")

    priors = {}
    for iid in item_ids:
        if item_params[iid]["n"] == 0:
            item_params[iid]["b"] = round(band_mean[bank_band[iid]], 4)
            item_params[iid]["prior"] = True

    cuts, monotonic = make_cuts({b: band_mean[b] for b in BANDS})
    if not monotonic:
        print("WARNING: band difficulties not monotonic -> calibration marked "
              "invalid (service will keep provisional heuristic)")

    out = {
        "data_kind": args.data_kind,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "rasch-1pl-jmle",
        "anchor": "mean(item difficulty)=0",
        "valid": bool(monotonic),
        "n_respondents": len(students),
        "n_responses": len(obs_raw),
        "n_items_scored": sum(1 for p in item_params.values() if p["n"] > 0),
        "n_items_prior": sum(1 for p in item_params.values() if p.get("prior")),
        "skipped_log_rows": skipped,
        "fit": info,
        "band_mean_difficulty": {b: round(band_mean[b], 4) for b in BANDS},
        "cuts": cuts,
        "items": item_params,
        "persons": person_params,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    print(f"band means : " + ", ".join(f"{b}={band_mean[b]:+.3f}" for b in BANDS))
    print(f"cuts       : " + ", ".join(f"{c:+.3f}" for c in cuts))
    print(f"prior items: {out['n_items_prior']}")
    print(f"valid      : {monotonic}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
