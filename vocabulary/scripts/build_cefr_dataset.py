#!/usr/bin/env python3
"""Phase 0 Day 1-2: merge CEFR-J (A1-B2) + Octanove C1/C2 into one gold dataset.

Outputs:
  data/processed/{dataset_all,train,dev,test}.jsonl
  data/reports/phase0_report.json  (data-quality sections; baseline added later)
"""
import csv
import io
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "data" / "reports"

LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
LEVEL_RANK = {l: i for i, l in enumerate(LEVELS)}
POS_FIX = {"vern": "verb"}  # typo in octanove file
SEED = 42
SPLIT_RATIOS = (0.8, 0.1, 0.1)


def read_csv_rows(path: Path):
    data = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return list(csv.DictReader(io.StringIO(text)))


def norm_pos(raw: str) -> str:
    p = (raw or "").strip().lower()
    return POS_FIX.get(p, p)


def main():
    random.seed(SEED)
    PROC.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    sources = [
        ("cefrj-1.5", RAW / "cefrj-vocabulary-profile-1.5.csv"),
        ("octanove-c1c2-1.0", RAW / "octanove-vocabulary-profile-c1c2-1.0.csv"),
    ]

    entries = {}          # (lemma, pos) -> row ; first-wins (cefrj processed first)
    missing = []          # rows with invalid CEFR or POS
    duplicates = 0        # same key + same label, dropped
    conflicts = []        # same key, different label
    total_raw = 0

    for source, path in sources:
        for row in read_csv_rows(path):
            total_raw += 1
            headword = (row.get("headword") or "").strip()
            pos = norm_pos(row.get("pos"))
            cefr = (row.get("CEFR") or "").strip().upper()
            if not headword:
                missing.append({"reason": "empty_headword", "source": source, "row": dict(row)})
                continue
            if pos not in {"noun", "verb", "adjective", "adverb", "pronoun", "preposition",
                           "determiner", "conjunction", "number", "modal auxiliary", "be-verb",
                           "do-verb", "have-verb", "infinitive-to", "interjection"}:
                missing.append({"reason": "bad_pos", "source": source, "headword": headword,
                                "pos": row.get("pos"), "cefr": cefr})
                continue
            if cefr not in LEVELS:
                missing.append({"reason": "bad_cefr", "source": source, "headword": headword,
                                "pos": pos, "cefr": row.get("CEFR")})
                continue

            variants = [v.strip().lower() for v in headword.split("/") if v.strip()]
            if not variants:
                missing.append({"reason": "empty_headword", "source": source, "row": dict(row)})
                continue
            for lemma in variants:
                key = (lemma, pos)
                if key not in entries:
                    entries[key] = {"lemma": lemma, "headword": headword, "pos": pos,
                                    "cefr": cefr, "source": source}
                elif entries[key]["cefr"] == cefr:
                    duplicates += 1
                else:
                    conflicts.append({
                        "lemma": lemma, "pos": pos,
                        "kept": {"cefr": entries[key]["cefr"], "source": entries[key]["source"]},
                        "dropped": {"cefr": cefr, "source": source},
                    })

    # ---- lemma-disjoint, label-stratified 80/10/10 split ----
    groups = defaultdict(list)
    for key, row in entries.items():
        groups[row["lemma"]].append(key)

    strata = defaultdict(list)
    for lemma, keys in groups.items():
        counts = Counter(entries[k]["cefr"] for k in keys)
        # dominant label; tie -> lower CEFR level
        dominant = min(counts, key=lambda l: (-counts[l], LEVEL_RANK[l]))
        strata[dominant].append(lemma)

    group_split = {}
    split_sizes = {"train": 0, "dev": 0, "test": 0}
    for dominant in LEVELS:
        lemmas = strata.get(dominant, [])
        random.shuffle(lemmas)
        n = len(lemmas)
        n_train = int(n * SPLIT_RATIOS[0])
        n_dev = int(n * SPLIT_RATIOS[1])
        if n >= 3:
            n_dev = max(n_dev, 1)
            n_train = max(n_train, 1)
        for i, lemma in enumerate(lemmas):
            if i < n_train:
                split = "train"
            elif i < n_train + n_dev:
                split = "dev"
            else:
                split = "test"
            group_split[lemma] = split
            split_sizes[split] += 1  # counts groups (lemmas) here; row counts below

    rows_out = []
    split_rows = {"train": [], "dev": [], "test": []}
    for (lemma, pos), row in sorted(entries.items()):
        split = group_split[lemma]
        rec = {"lemma": lemma, "pos": pos, "cefr": row["cefr"],
               "source": row["source"], "split": split}
        rows_out.append(rec)
        split_rows[split].append(rec)

    with (PROC / "dataset_all.jsonl").open("w", encoding="utf-8") as f:
        for rec in rows_out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for split, recs in split_rows.items():
        with (PROC / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def label_counts(recs):
        c = Counter(r["cefr"] for r in recs)
        return {l: c.get(l, 0) for l in LEVELS}

    multiword = sum(1 for l in groups if " " in l or "-" in l)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "cefrj": "The CEFR-J Wordlist Version 1.5. Compiled by Yukio Tono, "
                     "Tokyo University of Foreign Studies. Retrieved from "
                     "http://www.cefr-j.org/download.html (via github.com/"
                     "openlanguageprofiles/olp-en-cefrj) on "
                     + datetime.now(timezone.utc).strftime("%d/%m/%Y")
                     + ". Copyright Tono Laboratory at TUFS; free for research "
                       "and commercial use with acknowledgement.",
            "octanove": "Octanove Vocabulary Profile C1/C2 (ver 1.0), Octanove Labs, "
                        "CC BY-SA 4.0 (via github.com/openlanguageprofiles/olp-en-cefrj).",
            "evp": "English Vocabulary Profile (Cambridge) registration pending — "
                   "manual signup at englishprofile.org; bulk download availability "
                   "unconfirmed. Not required for A1-C2 coverage: CEFR-J + Octanove "
                   "already provide full A1-C2 labels. EVP deferred to Phase 1 "
                   "sense-level enrichment.",
        },
        "totals": {
            "raw_rows_read": total_raw,
            "entries_after_merge": len(rows_out),
            "unique_lemmas": len(groups),
            "multiword_or_hyphenated_lemmas": multiword,
        },
        "label_distribution": label_counts(rows_out),
        "splits": {
            name: {
                "rows": len(recs),
                "lemmas": sum(1 for l, s in group_split.items() if s == name),
                "labels": label_counts(recs),
                "sources": dict(Counter(r["source"] for r in recs)),
            }
            for name, recs in split_rows.items()
        },
        "split_method": "lemma-disjoint; groups stratified by dominant label; "
                        f"ratios {SPLIT_RATIOS}; seed {SEED}",
        "data_quality": {
            "missing_rows": len(missing),
            "missing_breakdown": dict(Counter(m["reason"] for m in missing)),
            "missing_examples": missing[:20],
            "duplicate_entries_dropped": duplicates,
            "conflicting_labels": len(conflicts),
            "conflict_resolution": "first-wins with source priority "
                                   "(CEFR-J 1.5 before Octanove); all conflicts logged",
            "conflict_examples": conflicts[:20],
        },
    }
    with (REPORTS / "phase0_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---- console summary ----
    print(f"raw rows read          : {total_raw}")
    print(f"entries after merge    : {len(rows_out)}")
    print(f"unique lemmas          : {len(groups)} (multiword/hyphen: {multiword})")
    print("label distribution     : " +
          ", ".join(f"{l}={c}" for l, c in report["label_distribution"].items()))
    for name in ("train", "dev", "test"):
        s = report["splits"][name]
        print(f"{name:<6} rows={s['rows']:<6} lemmas={s['rows'] and s['lemmas']:<6} "
              + ", ".join(f"{l}={s['labels'][l]}" for l in LEVELS))
    print(f"missing rows           : {len(missing)} {report['data_quality']['missing_breakdown']}")
    print(f"duplicates dropped     : {duplicates}")
    print(f"conflicts (label)      : {len(conflicts)}")
    print(f"\nwrote {PROC / 'dataset_all.jsonl'}")
    print(f"wrote {REPORTS / 'phase0_report.json'}")


if __name__ == "__main__":
    main()
