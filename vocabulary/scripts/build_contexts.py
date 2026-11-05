#!/usr/bin/env python3
"""Phase 1: build word-in-context training data for the CEFR classifier.

Context sources (priority fill): GEC train targets (learner text, domain-matched)
first, then Tatoeba English (clean, wide coverage). Lemmas with no sentence hit
become word-only examples (context = null).

Outputs: data/processed/contexts_{train,dev,test}.jsonl
Record: {lemma, pos, cefr, split, context, corpus}  (context=null -> word-only)
Target is marked in context as "lemma" (first occurrence, double quotes).
"""
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
GEC_TRAIN = ROOT.parent / "grammar" / "data" / "processed" / "train.jsonl"

LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
RESERVOIR_CAP = 40          # stored sentence ids per lemma per corpus
MIN_TOKENS, MAX_TOKENS = 4, 40
K_TRAIN, K_EVAL = 6, 4


def lemma_seed(lemma: str) -> int:
    return zlib.crc32(lemma.encode("utf-8"))


def sentence_iter():
    """Yield (corpus_name, raw_sentence)."""
    tat = RAW / "sentences.csv"
    if tat.exists():
        with tat.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[1] in ("en", "eng"):
                    yield "tatoeba", parts[2]
    with GEC_TRAIN.open(encoding="utf-8") as f:
        for line in f:
            yield "gec", json.loads(line)["target"]


def main():
    rng_master = random.Random(42)

    # ---- load dataset rows ----
    rows_by_split = {"train": [], "dev": [], "test": []}
    lemmas = {}
    with (PROC / "dataset_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows_by_split[r["split"]].append(r)
            lemmas.setdefault(r["lemma"], set()).add(r["cefr"])

    multi_label_lemmas = {l for l, c in lemmas.items() if len(c) > 1}

    single = {l for l in lemmas if " " not in l and "-" not in l}
    phrases = {l: l for l in lemmas if " " in l or "-" in l}
    phrase_parts = {l: [p for p in re.split(r"[\s\-]+", l) if p] for l in phrases}
    phrase_parts = {l: p for l, p in phrase_parts.items() if len(p) >= 2}
    phrase_re = {
        l: re.compile(r"(?<![A-Za-z])" + r"[\s\-]+".join(re.escape(x) for x in p)
                      + r"(?![A-Za-z])", re.IGNORECASE)
        for l, p in phrase_parts.items()
    }
    phrase_first = defaultdict(list)          # first token -> [lemma, ...]
    for l, parts in phrase_parts.items():
        phrase_first[WORD_RE.search(parts[0]).group().lower()].append(l)
    relevant = set(single) | set(phrase_first)

    print(f"lemmas: {len(lemmas)} (single: {len(single)}, phrase: {len(phrase_re)}), "
          f"multi-label lemmas: {len(multi_label_lemmas)}")

    # ---- stream corpora, reservoir-sample contexts per lemma ----
    res = {corpus: defaultdict(dict) for corpus in ("tatoeba", "gec")}
    # res[corpus][lemma] = {sid: text}  (dict = insertion order, capped)
    n_sent = 0
    for corpus, text in sentence_iter():
        n_sent += 1
        low = text.lower()
        toks = WORD_RE.findall(low)
        if not (MIN_TOKENS <= len(toks) <= MAX_TOKENS):
            continue
        store = res[corpus]
        seen = set()
        for tok in toks:
            if tok in relevant and tok not in seen:
                seen.add(tok)
                if tok in single:
                    d = store[tok]
                    if len(d) < RESERVOIR_CAP:
                        d[tok + str(n_sent)] = text      # unique key, value = text
                    else:
                        # reservoir replace: swap on the ordered dict position
                        keys = list(d.keys())
                        j = random.Random(lemma_seed(tok) + n_sent).randrange(n_sent)
                        if j < RESERVOIR_CAP:
                            d[keys[j]] = text
        for ft in seen:
            for l in phrase_first.get(ft, ()):
                if phrase_re[l].search(low):
                    d = store[l]
                    if len(d) < RESERVOIR_CAP:
                        d[l + str(n_sent)] = text
                    else:
                        keys = list(d.keys())
                        j = random.Random(lemma_seed(l) + n_sent).randrange(n_sent)
                        if j < RESERVOIR_CAP:
                            d[keys[j]] = text
        if n_sent % 500_000 == 0:
            print(f"  processed {n_sent} sentences...")

    print(f"total sentences scanned: {n_sent}")

    def contexts_for(lemma, k):
        """GEC half-quota first (domain), then Tatoeba fill. Deterministic."""
        gec_list = list(res["gec"].get(lemma, {}).values())
        tat_list = list(res["tatoeba"].get(lemma, {}).values())
        r = random.Random(lemma_seed(lemma))
        r.shuffle(gec_list)
        r.shuffle(tat_list)
        quota = k // 2
        chosen = gec_list[:quota] + tat_list[:max(0, k - len(gec_list[:quota]))]
        return chosen[:k]

    # ---- emit per-split context files ----
    summary = {}
    for split, recs in rows_by_split.items():
        k = K_TRAIN if split == "train" else K_EVAL
        out = []
        for r in recs:
            ctxs = contexts_for(r["lemma"], k)
            if not ctxs:
                out.append({**r, "context": None, "corpus": None})
            else:
                for c in ctxs:
                    out.append({**r, "context": c, "corpus": "gec" if c in
                                res["gec"].get(r["lemma"], {}).values() else "tatoeba"})
        with (PROC / f"contexts_{split}.jsonl").open("w", encoding="utf-8") as f:
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_rows = len(recs)
        n_with = sum(1 for r in recs if contexts_for(r["lemma"], k))
        summary[split] = {
            "rows": n_rows,
            "rows_with_context": n_with,
            "examples": len(out),
            "corpus_mix": dict(Counter(e["corpus"] for e in out if e["corpus"])),
        }
        print(f"{split:<6} rows={n_rows:<5} with_context={n_with:<5} "
              f"examples={len(out):<6} corpus={summary[split]['corpus_mix']}")

    (PROC / "contexts_summary.json").write_text(
        json.dumps({"k_train": K_TRAIN, "k_eval": K_EVAL,
                    "multi_label_lemmas": len(multi_label_lemmas),
                    "scanned_sentences": n_sent, "splits": summary},
                   indent=2), encoding="utf-8")

    # ---- show samples ----
    print("\nsample examples:")
    with (PROC / "contexts_train.jsonl").open(encoding="utf-8") as f:
        shown = 0
        for line in f:
            e = json.loads(line)
            if e["context"] and shown < 3 and e["lemma"] in ("march", "complexity", "warm"):
                print(f"  {e['lemma']} ({e['pos']}, {e['cefr']}, {e['corpus']}): {e['context']}")
                shown += 1


if __name__ == "__main__":
    main()
