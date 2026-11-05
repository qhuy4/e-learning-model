"""Free-text secondary signal: pure text analysis (no torch).

Pipeline: split sentences -> tokenize -> lemmatize (rules + irregulars) ->
drop very frequent function words (top-1000 by corpus rank) ->
model predicts band distribution per (lemma, POS) occurrence in its sentence ->
average rows per occurrence -> aggregate mean expected level -> band.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
FUNCTION_TOP = 1000
LOW_CONF_MIN = 15
MAX_SENT_WORDS = 80

IRREGULAR = {
    "is": "be", "are": "be", "was": "be", "were": "be", "am": "be", "been": "be",
    "has": "have", "had": "have",
    "does": "do", "did": "do",
    "goes": "go", "went": "go", "gone": "go",
    "took": "take", "taken": "take",
    "came": "come", "saw": "see", "seen": "see", "knew": "know", "known": "know",
    "got": "get", "gotten": "get", "made": "make", "said": "say", "thought": "think",
    "gave": "give", "given": "give", "found": "find", "told": "tell",
    "became": "become", "left": "leave", "felt": "feel", "brought": "bring",
    "began": "begin", "begun": "begin", "kept": "keep", "wrote": "write",
    "written": "write", "heard": "hear", "meant": "mean", "met": "meet",
    "paid": "pay", "sat": "sit", "spoke": "speak", "spoken": "speak",
    "led": "lead", "grew": "grow", "grown": "grow", "lost": "lose",
    "fell": "fall", "fallen": "fall", "sent": "send", "built": "build",
    "understood": "understand", "drew": "draw", "drawn": "draw",
    "broke": "break", "broken": "break", "spent": "spend", "rose": "rise",
    "risen": "rise", "drove": "drive", "driven": "drive", "bought": "buy",
    "wore": "wear", "worn": "wear", "chose": "choose", "chosen": "choose",
    "children": "child", "men": "man", "women": "woman", "feet": "foot",
    "teeth": "tooth", "mice": "mouse", "geese": "goose",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "more": "many", "most": "many", "further": "far", "furthest": "far",
}


@lru_cache(maxsize=1)
def lemma_rows():
    """lemma -> tuple of (pos, cefr)."""
    d = {}
    with (ROOT / "data/processed/dataset_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d.setdefault(r["lemma"], []).append((r["pos"], r["cefr"]))
    return {k: tuple(v) for k, v in d.items()}


@lru_cache(maxsize=1)
def function_words():
    """frozenset of lemmas ranked <= FUNCTION_TOP in Google Web 1T counts."""
    ranks = {}
    with (ROOT / "data/raw/count_1w.txt").open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            w = parts[0].lower()
            if w not in ranks:
                ranks[w] = len(ranks) + 1
            if len(ranks) >= FUNCTION_TOP * 3:
                break
    top = {w for w, r in ranks.items() if r <= FUNCTION_TOP}
    return frozenset(top)


def split_sentences(text):
    return [(m.start(), m.end(), m.group().strip())
            for m in re.finditer(r"[^.!?]+[.!?]*", text)
            if m.group().strip()]


def lemmatize(surface):
    w = surface.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]
    rows = lemma_rows()
    cands = [w]
    if w.endswith("'s") or w.endswith("s'"):
        cands.append(w.rstrip("'s") or w[:-2])
    if w.endswith("ies") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        cands.append(w[:-1])
    if w.endswith("ed") and len(w) > 4:
        if w.endswith("ied"):
            cands.append(w[:-3] + "y")
        cands.append(w[:-2])
        cands.append(w[:-2] + "e")
        base = w[:-2]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
            cands.append(base[:-1])
        cands.append(w[:-1])
    if w.endswith("ing") and len(w) > 5:
        cands.append(w[:-3] + "e")
        base = w[:-3]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        cands.append(base)
        cands.append(w[:-3])
    if w.endswith("ier") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("er") and len(w) > 4:
        cands.append(w[:-2])
        base = w[:-2]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        cands.append(base)
        cands.append(w[:-2] + "e")
    if w.endswith("iest") and len(w) > 5:
        cands.append(w[:-4] + "y")
    if w.endswith("est") and len(w) > 5:
        cands.append(w[:-3])
        base = w[:-3]
        if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        cands.append(base)
        cands.append(w[:-3] + "e")
    for c in cands:
        if c in rows:
            return c
    return None


def _window(sentence, target, max_words=MAX_SENT_WORDS):
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    t = target.lower()
    idx = next((i for i, w in enumerate(words)
                if w.lower().strip(".,!?;:\"()") == t), 0)
    start = max(0, idx - max_words // 2)
    return " ".join(words[start:start + max_words])


def _mark(surface, sentence):
    pat = re.compile(r"(?<![A-Za-z])" + re.escape(surface) + r"(?![A-Za-z])",
                     re.IGNORECASE)
    m = pat.search(sentence)
    if not m:
        return sentence
    return sentence[:m.start()] + '"' + m.group() + '"' + sentence[m.end():]


def build_occurrences(text):
    """Token occurrences -> model-ready inputs.

    Returns (occurrences, inputs):
      occurrences: [{surface, lemma, sentence}] for analyzed tokens only
      inputs: [{occ, lemma, pos, context}] one per (occurrence, POS row)
    """
    rows = lemma_rows()
    fwords = function_words()
    sents = split_sentences(text)
    occurrences, inputs = [], []
    known = function_excluded = total = 0
    ptr = 0
    for m in WORD_RE.finditer(text):
        total += 1
        surface = m.group()
        while ptr < len(sents) - 1 and m.start() >= sents[ptr][1]:
            ptr += 1
        sent_text = sents[ptr][2] if sents else text
        lemma = lemmatize(surface)
        if lemma is None:
            continue
        known += 1
        if lemma in fwords:
            function_excluded += 1
            continue
        occ = len(occurrences)
        ctx = _mark(surface, _window(sent_text, surface))
        occurrences.append({"surface": surface, "lemma": lemma, "sentence": ctx})
        for pos, _ in rows[lemma]:
            inputs.append({"occ": occ, "lemma": lemma, "pos": pos, "context": ctx})
    stats = {"total_tokens": total, "known_tokens": known,
             "function_words_excluded": function_excluded}
    return occurrences, inputs, stats


def aggregate(occurrences, inputs, probs, stats):
    """probs: list aligned with inputs, each a 6-vector."""
    if not occurrences:
        return {"band": None, "mean_level": None, "analyzed_tokens": 0,
                "low_confidence": True,
                "note": "no analyzable content words found"}
    sums = [[0.0] * len(LEVELS) for _ in occurrences]
    counts = [0] * len(occurrences)
    for inp, p in zip(inputs, probs):
        s = sums[inp["occ"]]
        counts[inp["occ"]] += 1
        for k in range(len(LEVELS)):
            s[k] += p[k]
    tokens = []
    dist = {l: 0 for l in LEVELS}
    for i, occ in enumerate(occurrences):
        n = counts[i] or 1
        p = [v / n for v in sums[i]]
        exp = sum(k * p[k] for k in range(len(LEVELS)))
        tokens.append({"token": occ["surface"], "level": round(exp, 2),
                       "band": LEVELS[max(range(6), key=lambda k: p[k])]})
        dist[tokens[-1]["band"]] += 1
    mean_level = sum(t["level"] for t in tokens) / len(tokens)
    band = LEVELS[max(0, min(5, round(mean_level)))]
    top = sorted(tokens, key=lambda t: -t["level"])[:5]
    return {
        "band": band,
        "mean_level": round(mean_level, 2),
        "analyzed_tokens": len(tokens),
        "distribution": dist,
        "top_words": top,
        "low_confidence": len(tokens) < LOW_CONF_MIN,
    }


def analyze(text, predict):
    occurrences, inputs, stats = build_occurrences(text)
    probs = predict(inputs) if inputs else []
    result = aggregate(occurrences, inputs, probs, stats)
    coverage = (stats["known_tokens"] / stats["total_tokens"]
                if stats["total_tokens"] else 0.0)
    result.update({
        "total_tokens": stats["total_tokens"],
        "known_tokens": stats["known_tokens"],
        "function_words_excluded": stats["function_words_excluded"],
        "coverage": round(coverage, 3),
        "band_source": "freetext-model",
        "method": "distilroberta word-in-context over non-function-word tokens; "
                  "POS rows averaged per occurrence",
        "note": "secondary signal — combine with quiz result in analysis",
    })
    if result["band"] is None:
        result["note"] = "no analyzable content words found"
    return result
