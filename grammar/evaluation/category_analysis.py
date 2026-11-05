import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# User-facing category mapping from ERRANT types
CATEGORY_MAP = {
    "verb_tense": lambda c: "VERB:TENSE" in c or "VERB:SVA" in c
    or "VERB:FORM" in c or "VERB:INFL" in c,
    "articles": lambda c: c.endswith(":DET"),
    "prepositions": lambda c: c.endswith(":PREP"),
    "spelling": lambda c: c.endswith(":SPELL") or c.endswith(":ORTH"),
    "punctuation": lambda c: c.endswith(":PUNCT") or c.endswith(":WO")
    or c.endswith(":MORPH") is False and False,
    "word_choice": lambda c: c.split(":")[-1] in (
        "NOUN", "VERB", "ADJ", "ADV", "OTHER", "CONJ", "CONTR",
        "PRON", "PART", "NUM", "POSS", "INFL",
    ) or c.endswith(":NOUN") or c.endswith(":VERB"),
    "other": lambda c: True,
}

# Ordered so first match wins (other = catch-all last)
CATEGORY_ORDER = [
    "verb_tense", "articles", "prepositions", "spelling",
    "punctuation", "word_choice", "other",
]


def bucket_of(cat: str) -> str:
    for name in CATEGORY_ORDER:
        if name == "other":
            return "other"
        if CATEGORY_MAP[name](cat):
            return name
    return "other"


def parse_compare_cats(stdout: str):
    """Parse `errant_compare -cat 3` per-category table."""
    rows = {}
    pattern = re.compile(
        r"^([MRU]:\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
    )
    for line in stdout.splitlines():
        m = pattern.match(line.strip())
        if m:
            cat, tp, fp, fn, p, r, f = m.groups()
            rows[cat] = {
                "tp": int(tp), "fp": int(fp), "fn": int(fn),
                "precision": float(p), "recall": float(r), "f05": float(f),
            }
    return rows


def aggregate(rows: dict):
    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for cat, m in rows.items():
        b = bucket_of(cat)
        agg[b]["tp"] += m["tp"]
        agg[b]["fp"] += m["fp"]
        agg[b]["fn"] += m["fn"]

    out = {}
    for b, c in agg.items():
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f05 = (
            (1 + 0.25) * p * r / (0.25 * p + r)
            if (p and r)
            else 0.0
        )
        out[b] = {**c, "precision": round(p, 4),
                  "recall": round(r, 4), "f05": round(f05, 4)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    env = {**__import__("os").environ, "PYTHONUTF8": "1"}
    exe = Path(sys.executable).parent / "errant_compare.exe"
    r = subprocess.run(
        [str(exe), "-hyp", args.hyp, "-ref", args.ref, "-cat", "3"],
        check=True, capture_output=True, text=True, env=env,
    )

    cat_rows = parse_compare_cats(r.stdout)
    if not cat_rows:
        raise SystemExit(f"No categories parsed.\n{r.stdout[:2000]}")

    result = {
        "per_category": cat_rows,
        "aggregated": aggregate(cat_rows),
        "category_mapping": {
            k: bucket_of(k) for k in sorted(cat_rows)
        },
    }

    print(f"{'Bucket':<16}{'TP':>6}{'FP':>6}{'FN':>6}"
          f"{'P':>9}{'R':>9}{'F0.5':>9}")
    for b, m in sorted(
        result["aggregated"].items(), key=lambda x: -x[1]["f05"]
    ):
        print(f"{b:<16}{m['tp']:>6}{m['fp']:>6}{m['fn']:>6}"
              f"{m['precision']:>9.4f}{m['recall']:>9.4f}{m['f05']:>9.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(f"\nSaved: {args.out}")

    # Also dump raw
    print("\n--- raw -cat 3 ---")
    print(r.stdout)


if __name__ == "__main__":
    main()
