#!/usr/bin/env python3
"""Lemma coverage of candidate context corpora (decides Phase-1 context sources)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEC_TRAIN = ROOT.parent / "grammar" / "data" / "processed" / "train.jsonl"
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def lemma_map():
    lemmas = {}
    for line in (ROOT / "data/processed/dataset_all.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        lemmas.setdefault(r["lemma"], set()).add(r["cefr"])
    return lemmas


def gec_sentences():
    sents = []
    with GEC_TRAIN.open(encoding="utf-8") as f:
        for line in f:
            sents.append(json.loads(line)["target"])
    return sents


def tatoeba_sentences(path: Path):
    """Yield English sentences (streams; does not load whole file)."""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[1] in ("en", "eng"):
                yield parts[2]


def report(name, sentences, lemmas):
    types = set()
    n = 0
    for s in sentences:
        n += 1
        types.update(w.lower() for w in WORD_RE.findall(s))
    single = {l for l in lemmas if " " not in l and "-" not in l}
    multi = set(lemmas) - single
    hit = {l for l in single if l in types}
    print(f"{name}: {n} sentences")
    print(f"  single lemmas covered: {len(hit)}/{len(single)} ({len(hit)/len(single):.1%}); "
          f"multi/hyphen lemmas: {len(multi)}")
    by = {}
    for l, cefs in lemmas.items():
        for c in cefs:
            by.setdefault(c, [0, 0])
            by[c][1] += 1
            if l in hit or l in multi:
                by[c][0] += 1
    for c in LEVELS:
        h, n = by[c]
        print(f"  {c}: {h}/{n} ({h/n:.0%})")
    return hit


def main():
    lemmas = lemma_map()
    print(f"dataset lemmas: {len(lemmas)}")
    gec = gec_sentences()
    gec_hit = report("GEC train targets", gec, lemmas)
    tat_path = ROOT / "data/raw/sentences.csv"
    if tat_path.exists():
        tat = tatoeba_sentences(tat_path)
        tat_hit = report("Tatoeba", tat, lemmas)
        single = {l for l in lemmas if " " not in l and "-" not in l}
        union = gec_hit | tat_hit
        print(f"UNION single-lemma coverage: {len(union)}/{len(single)} ({len(union)/len(single):.1%})")
    else:
        print("Tatoeba file not present (optional)")


if __name__ == "__main__":
    main()
