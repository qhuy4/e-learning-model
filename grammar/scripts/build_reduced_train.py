"""Build reduced-train artifacts for production retrain.

Steps:
1. ABC.train.reduced.bea19.m2 -> train_reduced.jsonl (source/target pairs)
2. Export orig/cor txt
3. ERRANT re-annotation -> train_reduced.m2 (same protocol as original train.m2)
4. Apply the winning recipe (balanced/v6) via --recipe
"""
import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from sacremoses import MosesDetokenizer

sys.path.insert(0, str(Path(__file__).parent))
from parse_m2 import parse_m2  # noqa: E402

DETOK = MosesDetokenizer(lang="en")

REDUCED_M2 = Path("grammar/data/raw/ABC.train.reduced.bea19.m2")
OUT_DIR = Path("grammar/data/processed")

# bea5 recipe (create_balanced_dataset.py)
BALANCED_TARGETS = {
    "R:VERB", "R:NOUN", "R:ADV", "R:OTHER", "R:ADJ", "R:VERB:TENSE",
}
BALANCED_WEIGHT = 2

# bea6 recipe (create_train_v6.py)
V6_WEAK = {
    "R:OTHER", "R:VERB", "R:NOUN", "R:ADV", "M:OTHER", "U:OTHER",
}
V6_WEIGHT = 3
V6_NOOP_KEEP = 0.25

SEED = 42


def apply_edits(tokens, annotations):
    result = tokens.copy()
    for a in reversed(annotations):
        if a["error_type"] == "noop":
            continue
        repl = a["correction"].split() if a["correction"] else []
        result[a["start"]:a["end"]] = repl
    return result


def build_jsonl():
    data = parse_m2(REDUCED_M2)
    samples, skipped = [], []
    for i, item in enumerate(data):
        src_tokens = item["source"].split()
        tgt_tokens = apply_edits(src_tokens, item["annotations"])
        src = DETOK.detokenize(src_tokens)
        tgt = DETOK.detokenize(tgt_tokens)
        if not tgt.strip():
            skipped.append(i)
            continue
        samples.append({"source": src, "target": tgt})
    return samples, skipped


def save_jsonl(path: Path, samples):
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def run_errant(orig: Path, cor: Path, out: Path):
    env = {**__import__("os").environ, "PYTHONUTF8": "1"}
    exe = Path(sys.executable).parent / "errant_parallel.exe"
    subprocess.run(
        [str(exe), "-orig", str(orig), "-cor", str(cor),
         "-out", str(out), "-tok"],
        check=True, env=env,
    )


def load_jsonl_file(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_categories(path: Path):
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    all_cats = []
    for block in blocks:
        lines = block.splitlines()
        if not lines:
            continue
        cats = set()
        for line in lines[1:]:
            if not line.startswith("A "):
                continue
            parts = line.split("|||")
            if len(parts) >= 2 and parts[1] != "noop":
                cats.add(parts[1])
        all_cats.append(cats)
    return all_cats


def recipe_balanced(samples, cats):
    out = []
    n_dup = 0
    for s, c in zip(samples, cats):
        w = BALANCED_WEIGHT if (c & BALANCED_TARGETS) else 1
        if w > 1:
            n_dup += 1
        out.extend(s.copy() for _ in range(w))
    random.Random(SEED).shuffle(out)
    return out, n_dup


def recipe_v6(samples, cats):
    random.seed(SEED)
    out = []
    n_noop = n_noop_kept = n_weak = 0
    for s, c in zip(samples, cats):
        is_noop = s["source"].strip() == s["target"].strip() or not c
        if is_noop:
            n_noop += 1
            if random.random() > V6_NOOP_KEEP:
                continue
            n_noop_kept += 1
            out.append(s.copy())
            continue
        w = V6_WEIGHT if (c & V6_WEAK) else 1
        if w > 1:
            n_weak += 1
        out.extend(s.copy() for _ in range(w))
    random.shuffle(out)
    return out, {"noop_total": n_noop, "noop_kept": n_noop_kept, "weak_dup": n_weak}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=["plain", "balanced", "v6"], required=True)
    parser.add_argument("--reuse", action="store_true",
                        help="Reuse existing train_reduced.{jsonl,m2} if present")
    args = parser.parse_args()

    base_jsonl = OUT_DIR / "train_reduced.jsonl"
    reduced_m2 = OUT_DIR / "train_reduced.m2"

    if args.reuse and base_jsonl.exists() and reduced_m2.exists():
        print("Reusing existing base artifacts")
        samples = load_jsonl_file(base_jsonl)
    else:
        samples, skipped = build_jsonl()
        print(f"Reduced jsonl rows: {len(samples)} (skipped {len(skipped)})")

        save_jsonl(base_jsonl, samples)

        orig_txt = OUT_DIR / "train_reduced.orig.txt"
        cor_txt = OUT_DIR / "train_reduced.cor.txt"
        orig_txt.write_text(
            "\n".join(s["source"].strip() for s in samples) + "\n",
            encoding="utf-8",
        )
        cor_txt.write_text(
            "\n".join(s["target"].strip() for s in samples) + "\n",
            encoding="utf-8",
        )

        print("ERRANT re-annotation...")
        run_errant(orig_txt, cor_txt, reduced_m2)

    cats = parse_categories(reduced_m2)
    assert len(cats) == len(samples), (len(cats), len(samples))

    if args.recipe == "plain":
        final, info = samples, None
        out_path = OUT_DIR / "train_reduced_plain.jsonl"
    elif args.recipe == "balanced":
        final, info = recipe_balanced(samples, cats)
        out_path = OUT_DIR / "train_reduced_balanced.jsonl"
    else:
        final, info = recipe_v6(samples, cats)
        out_path = OUT_DIR / "train_reduced_v6.jsonl"

    save_jsonl(out_path, final)
    print(f"Recipe: {args.recipe} -> {len(final)} rows, info={info}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
