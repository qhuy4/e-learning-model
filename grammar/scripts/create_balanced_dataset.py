import json
import random
from collections import Counter
from pathlib import Path


TRAIN_M2 = Path("grammar/data/processed/train.m2")
TRAIN_JSONL = Path("grammar/data/processed/train.jsonl")
OUTPUT_JSONL = Path("grammar/data/processed/train_balanced.jsonl")

TARGET_CATEGORIES = {
    "R:VERB",
    "R:NOUN",
    "R:ADV",
    "R:OTHER",
    "R:ADJ",
    "R:VERB:TENSE",
}

DUPLICATE_WEIGHT = 2
RANDOM_SEED = 42


def parse_m2_categories(path: Path):
    """
    Return one set of error categories for each sentence,
    preserving the exact sentence order from train.m2.
    """

    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")

    all_categories = []

    for block in blocks:
        lines = block.splitlines()

        if not lines:
            continue

        categories = set()

        for line in lines[1:]:
            if not line.startswith("A "):
                continue

            parts = line.split("|||")

            if len(parts) < 2:
                continue

            error_type = parts[1]

            if error_type == "noop":
                continue

            categories.add(error_type)

        all_categories.append(categories)

    return all_categories


def load_jsonl(path: Path):
    samples = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            samples.append(json.loads(line))

    return samples


def main():
    random.seed(RANDOM_SEED)

    print("Loading train.m2...")
    m2_categories = parse_m2_categories(TRAIN_M2)

    print("Loading train.jsonl...")
    samples = load_jsonl(TRAIN_JSONL)

    print()

    if len(m2_categories) != len(samples):
        raise ValueError(
            f"Sentence count mismatch!\n"
            f"train.m2    : {len(m2_categories)}\n"
            f"train.jsonl : {len(samples)}"
        )

    print(f"Original samples: {len(samples)}")

    # Statistics before balancing
    before = Counter()

    for categories in m2_categories:
        for category in categories:
            before[category] += 1

    # Create balanced dataset
    balanced_samples = []

    duplicated_count = 0

    for sample, categories in zip(samples, m2_categories):

        has_target_category = bool(
            categories & TARGET_CATEGORIES
        )

        weight = (
            DUPLICATE_WEIGHT
            if has_target_category
            else 1
        )

        if weight > 1:
            duplicated_count += 1

        for _ in range(weight):
            # IMPORTANT:
            # Keep the original source + target unchanged.
            balanced_samples.append(sample.copy())

    random.shuffle(balanced_samples)

    print(f"Target samples duplicated: {duplicated_count}")
    print(f"Balanced samples: {len(balanced_samples)}")

    print()
    print("=== Target category sentence counts ===")

    for category in sorted(TARGET_CATEGORIES):
        print(
            f"{category:<15}"
            f"{before[category]:>7}"
        )

    OUTPUT_JSONL.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSONL.open(
        "w",
        encoding="utf-8",
    ) as f:
        for sample in balanced_samples:
            f.write(
                json.dumps(
                    sample,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print()
    print(f"Saved: {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()