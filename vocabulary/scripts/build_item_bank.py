#!/usr/bin/env python3
"""Phase 2: build the cloze gap-fill item bank (72 items = 12 per CEFR band).

Item = sentence with target word blanked + 4 word options (answer = the surface
form that was in the sentence; distractors = same-POS lemmas from adjacent
bands). Contexts reused from contexts_*.jsonl; target slot must be base-form
(span == lemma) so all same-POS options are grammatical fits.

Also records the neural model's predicted band for each item (quality metadata:
model agreement with the item's gold band).

Output: data/processed/item_bank.json
"""
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cefr_common import LEVELS, LEVEL_TO_ID, mark_target, target_pattern

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "cefr-distilroberta"
OUT = PROC / "item_bank.json"

SEED = 42
ITEMS_PER_BAND = 12          # 12 * 6 = 72 (bank target 60-72)
MAX_PER_POS = 6              # per band
MIN_TOKENS, MAX_TOKENS = 6, 30
POS_ORDER = ["noun", "verb", "adjective", "adverb", "preposition",
             "determiner", "pronoun", "conjunction"]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
GAP = "_______"


def seed_of(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def load_contexts():
    rows = []
    for split in ("train", "dev", "test"):
        with (PROC / f"contexts_{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["context"]:
                    rows.append(r)
    return rows


def usable(r):
    """Base-form target slot + reasonable sentence length."""
    m = target_pattern(r["lemma"]).search(r["context"])
    if not m:
        return None
    if len(target_pattern(r["lemma"]).findall(r["context"])) != 1:
        return None                     # target appears twice -> answer would leak
    span = m.group()
    if span.casefold() != r["lemma"].casefold():
        return None                     # inflected slot — excluded
    if not (MIN_TOKENS <= len(WORD_RE.findall(r["context"])) <= MAX_TOKENS):
        return None
    if r["lemma"] in ("a", "i"):        # degenerate gap targets
        return None
    return m


def select_targets(candidates):
    """12 per band, unique lemma, POS capped, deterministic."""
    by_band = defaultdict(list)
    for r in candidates:
        by_band[r["cefr"]].append(r)

    used_lemmas = set()
    selected = []
    for band in LEVELS:
        rng = random.Random(SEED + LEVELS.index(band))
        by_pos = defaultdict(list)
        for r in sorted(by_band[band], key=lambda x: (x["lemma"], x["pos"])):
            by_pos[r["pos"]].append(r)
        for pos in by_pos:
            rng.shuffle(by_pos[pos])
        pos_counts = Counter()
        picked = []
        order = [p for p in POS_ORDER if p in by_pos] + \
                [p for p in by_pos if p not in POS_ORDER]
        while len(picked) < ITEMS_PER_BAND:
            progressed = False
            for pos in order:
                if by_pos[pos] and pos_counts[pos] < MAX_PER_POS:
                    r = by_pos[pos].pop()
                    if r["lemma"] in used_lemmas:
                        continue
                    picked.append(r)
                    used_lemmas.add(r["lemma"])
                    pos_counts[pos] += 1
                    progressed = True
                    if len(picked) >= ITEMS_PER_BAND:
                        break
            if not progressed:
                break
        selected.extend(picked)
        if len(picked) < ITEMS_PER_BAND:
            print(f"WARNING: band {band} only got {len(picked)} items")
    return selected


def make_distractors(item, rows_by_band_pos, target_lemmas):
    idx = LEVELS.index(item["cefr"])
    rng = random.Random(seed_of(item["item_id"]))

    def ok(r):
        if " " in r["lemma"] or "-" in r["lemma"] or r["lemma"] == item["lemma"]:
            return False
        return not target_pattern(r["lemma"]).search(item["context"])

    def pool(level):
        if not (0 <= level < len(LEVELS)):
            return []
        p = [r for r in rows_by_band_pos[(LEVELS[level], item["pos"])] if ok(r)]
        p.sort(key=lambda r: r["lemma"])
        rng.shuffle(p)
        # prefer lemmas that are not themselves bank targets
        return sorted(p, key=lambda r: r["lemma"] in target_lemmas)

    desired = []
    for level in (idx - 1, idx + 1, idx):
        if 0 <= level < len(LEVELS) and level not in desired:
            desired.append(level)
    chosen = []
    for level in desired:
        for r in pool(level):
            if r["lemma"] not in {c["lemma"] for c in chosen}:
                chosen.append(r)
                break
    if len(chosen) < 3:                  # fallback: fill from any same-POS band
        for level in range(len(LEVELS)):
            if len(chosen) >= 3:
                break
            for r in pool(level):
                if len(chosen) >= 3:
                    break
                if r["lemma"] not in {c["lemma"] for c in chosen}:
                    chosen.append(r)
    return [c["lemma"] for c in chosen[:3]]


def predict_bands(items):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    with torch.no_grad():
        for it in items:
            text_a = f"{it['lemma']} ({it['pos']})"
            enc = tokenizer(text_a, text_pair=mark_target(it["lemma"], it["context"]),
                            truncation=True, max_length=128, return_tensors="pt").to(device)
            pred = model(**enc).logits.argmax(-1).item()
            it["model_pred_band"] = LEVELS[pred]
            it["model_agrees"] = (pred == LEVEL_TO_ID[it["cefr"]])


def main():
    rows = load_contexts()
    candidates = []
    for r in rows:
        m = usable(r)
        if m:
            candidates.append(r)
    print(f"context rows: {len(rows)}, usable base-form slots: {len(candidates)}")

    selected = select_targets(candidates)
    target_lemmas = {r["lemma"] for r in selected}
    print(f"selected targets: {len(selected)} "
          f"({dict(Counter(r['cefr'] for r in selected))})")

    rows_by_band_pos = defaultdict(list)
    for r in candidates:
        rows_by_band_pos[(r["cefr"], r["pos"])].append(r)

    items = []
    band_n = Counter()
    for r in selected:
        band_n[r["cefr"]] += 1
        item_id = f"{r['cefr']}-{band_n[r['cefr']]:02d}"
        m = target_pattern(r["lemma"]).search(r["context"])
        span = m.group()
        answer = span.casefold()
        context_gap = r["context"][:m.start()] + GAP + r["context"][m.end():]
        distractors = make_distractors({"cefr": r["cefr"], "pos": r["pos"],
                                        "lemma": r["lemma"], "item_id": item_id,
                                        "context": r["context"]},
                                       rows_by_band_pos, target_lemmas)
        if len(distractors) < 3:
            print(f"WARNING: {item_id} got only {len(distractors)} distractors")
            continue
        options = [answer] + distractors
        rng = random.Random(seed_of(item_id + "-opts"))
        rng.shuffle(options)
        items.append({
            "item_id": item_id,
            "cefr": r["cefr"],
            "lemma": r["lemma"],
            "pos": r["pos"],
            "answer": answer,
            "options": options,
            "correct_index": options.index(answer),
            "question": context_gap,
            "context": r["context"],
            "corpus": r["corpus"],
            "split_of_lemma": r["split"],
        })

    predict_bands(items)

    meta = {
        "version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_items": len(items),
        "items_per_band": ITEMS_PER_BAND,
        "form_size": 30,
        "form_rule": "5 random items per band (6 bands)",
        "band_counts": dict(Counter(i["cefr"] for i in items)),
        "pos_counts": dict(Counter(i["pos"] for i in items)),
        "model_agreement_rate": round(
            sum(1 for i in items if i["model_agrees"]) / max(1, len(items)), 4),
        "distractor_rule": "same POS; one from band-1, one from band+1, one from "
                           "same band (clamped); non-target lemmas preferred",
        "slot_rule": "target span must equal lemma (base-form slot) so all "
                     "same-POS options are grammatical",
        "seed": SEED,
        "sources": ["CEFR-J v1.5 + Octanove C1/C2 labels",
                    "contexts: Tatoeba EN + GEC train targets",
                    f"model: {MODEL_DIR.name} (agreement metadata only)"],
    }
    OUT.write_text(json.dumps({"meta": meta, "items": items},
                              ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- validation ----
    assert len(items) == sum(meta["band_counts"].values())
    for it in items:
        assert len(it["options"]) == 4 and len(set(it["options"])) == 4
        assert it["answer"] in it["options"]
        assert it["correct_index"] == it["options"].index(it["answer"])
        assert GAP in it["question"] and it["answer"] not in it["question"]
        assert it["cefr"] in LEVELS

    print(f"\nbank written: {OUT} ({len(items)} items)")
    print(f"band counts : {meta['band_counts']}")
    print(f"pos counts  : {meta['pos_counts']}")
    print(f"model agree : {meta['model_agreement_rate']:.1%} "
          f"({sum(1 for i in items if i['model_agrees'])}/{len(items)})")


if __name__ == "__main__":
    main()
