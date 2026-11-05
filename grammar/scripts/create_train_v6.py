import json
import random
from collections import Counter
from pathlib import Path


TRAIN_M2 = Path("grammar/data/processed/train.m2")
TRAIN_JSONL = Path("grammar/data/processed/train.jsonl")
OUTPUT_JSONL = Path("grammar/data/processed/train_v6.jsonl")

# Categories where v5 had low recall / F0.5
WEAK_CATEGORIES = {
    "R:OTHER",
    "R:VERB",
    "R:NOUN",
    "R:ADV",
    "M:OTHER",
    "U:OTHER",
}

DUPLICATE_WEIGHT = 3
NOOP_KEEP_RATIO = 0.25
RANDOM_SEED = 42


def parse_m2_categories(path: Path):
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

    before = Counter()

    for categories in m2_categories:
        for category in categories:
            before[category] += 1

    noop_total = 0
    noop_kept = 0
    weak_duplicated = 0

    v6_samples = []

    for sample, categories in zip(samples, m2_categories):
        is_noop = (
            sample["source"].strip() == sample["target"].strip()
            or not categories
        )

        if is_noop:
            noop_total += 1

            if random.random() > NOOP_KEEP_RATIO:
                continue

            noop_kept += 1
            v6_samples.append(sample.copy())
            continue

        has_weak = bool(categories & WEAK_CATEGORIES)
        weight = DUPLICATE_WEIGHT if has_weak else 1

        if weight > 1:
            weak_duplicated += 1

        for _ in range(weight):
            v6_samples.append(sample.copy())

    random.shuffle(v6_samples)

    original_noop = sum(
        1
        for sample, categories in zip(samples, m2_categories)
        if sample["source"].strip() == sample["target"].strip()
        or not categories
    )

    print(f"No-op samples      : {original_noop}")
    print(
        f"No-op kept ({NOOP_KEEP_RATIO:.0%}) : {noop_kept}"
    )
    print(f"Weak-cat duplicated: {weak_duplicated}")
    print(f"V6 samples         : {len(v6_samples)}")

    print()
    print("=== Weak category sentence counts ===")

    for category in sorted(WEAK_CATEGORIES):
        print(f"{category:<15}{before[category]:>7}")

    OUTPUT_JSONL.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSONL.open(
        "w",
        encoding="utf-8",
    ) as f:
        for sample in v6_samples:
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
