import argparse
import json
import random
from pathlib import Path

from sacremoses import MosesDetokenizer

RAW_TRAIN = Path("grammar/data/raw/ABC.train.gold.bea19.m2")

REDUCED_TRAIN_M2 = Path("grammar/data/raw/ABC.train.reduced.bea19.m2")
TEST_GOLD_M2 = Path("grammar/data/processed/test_gold_raw.m2")
TEST_JSONL = Path("grammar/data/processed/test.jsonl")
TEST_GOLD_ALIGNED = Path("grammar/data/processed/test_gold_aligned.m2")

TEST_SIZE = 2000
RANDOM_SEED = 42

detokenizer = MosesDetokenizer(lang="en")


def parse_m2_blocks(path: Path):
    text = path.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    raw_blocks = text.strip().split("\n\n")
    blocks = []

    for block in raw_blocks:
        lines = block.splitlines()
        if not lines:
            continue
        if not lines[0].startswith("S "):
            raise ValueError(f"Invalid M2 block: {lines[0]}")
        blocks.append(lines)

    return blocks


def apply_edits(tokens, annotations):
    result = tokens.copy()

    for ann in reversed(annotations):
        if ann["error_type"] == "noop":
            continue
        replacement = ann["correction"].split() if ann["correction"] else []
        result[ann["start"]:ann["end"]] = replacement

    return result


def block_to_annotation(block_lines):
    annotations = []
    for line in block_lines[1:]:
        if not line.startswith("A "):
            continue
        parts = line.split("|||")
        span = parts[0].split()
        annotations.append({
            "start": int(span[1]),
            "end": int(span[2]),
            "error_type": parts[1],
            "correction": parts[2] if len(parts) > 2 else "",
        })
    return annotations


def build_jsonl(blocks):
    samples = []
    skipped_indexes = []

    for index, block in enumerate(blocks):
        source_tokens = block[0][2:].split()
        annotations = block_to_annotation(block)
        target_tokens = apply_edits(source_tokens, annotations)

        source = detokenizer.detokenize(source_tokens)
        target = detokenizer.detokenize(target_tokens)

        if not target.strip():
            skipped_indexes.append(index)
            continue

        samples.append({"source": source, "target": target})

    return samples, skipped_indexes


def write_m2(path: Path, blocks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for block in blocks:
            f.write("\n".join(block))
            f.write("\n\n")


def write_jsonl(path: Path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Create held-out test split from raw BEA train"
    )
    parser.add_argument("--test-size", type=int, default=TEST_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing split files",
    )
    args = parser.parse_args()

    for p in (REDUCED_TRAIN_M2, TEST_GOLD_M2, TEST_JSONL, TEST_GOLD_ALIGNED):
        if p.exists() and not args.force:
            raise SystemExit(
                f"{p} already exists. Refusing to overwrite without --force."
            )

    blocks = parse_m2_blocks(RAW_TRAIN)
    print(f"Raw train blocks: {len(blocks)}")

    indices = list(range(len(blocks)))
    random.Random(args.seed).shuffle(indices)

    test_indices = sorted(indices[: args.test_size])
    train_indices = sorted(indices[args.test_size:])

    test_blocks = [blocks[i] for i in test_indices]
    train_blocks = [blocks[i] for i in train_indices]

    print(f"Test blocks     : {len(test_blocks)}")
    print(f"Reduced train   : {len(train_blocks)}")

    write_m2(TEST_GOLD_M2, test_blocks)
    write_m2(REDUCED_TRAIN_M2, train_blocks)

    test_samples, skipped = build_jsonl(test_blocks)
    print(f"Test jsonl rows : {len(test_samples)} (skipped empty: {len(skipped)})")

    if skipped:
        print(f"Skipped test indexes: {skipped}")

    write_jsonl(TEST_JSONL, test_samples)

    kept_blocks = [
        b for i, b in enumerate(test_blocks) if i not in set(skipped)
    ]
    write_m2(TEST_GOLD_ALIGNED, kept_blocks)

    assert len(kept_blocks) == len(test_samples)
    assert len(REDUCED_TRAIN_M2.read_text(encoding="utf-8").strip().split("\n\n")) == len(train_blocks)

    manifest = {
        "source": str(RAW_TRAIN),
        "seed": args.seed,
        "test_size": args.test_size,
        "raw_total": len(blocks),
        "test_blocks": len(test_blocks),
        "train_blocks": len(train_blocks),
        "test_jsonl_rows": len(test_samples),
        "test_skipped_empty_target_indexes": skipped,
        "test_indexes": test_indices,
    }
    manifest_path = Path("grammar/data/processed/test_split_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print()
    print(f"Test gold raw   : {TEST_GOLD_M2}")
    print(f"Test jsonl      : {TEST_JSONL}")
    print(f"Test gold align : {TEST_GOLD_ALIGNED}")
    print(f"Reduced train   : {REDUCED_TRAIN_M2}")
    print(f"Manifest        : {manifest_path}")


if __name__ == "__main__":
    main()
