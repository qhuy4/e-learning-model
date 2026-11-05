import json
import sys
from pathlib import Path

from sacremoses import MosesDetokenizer

from parse_m2 import parse_m2


detokenizer = MosesDetokenizer(lang="en")


def apply_edits(tokens, annotations):
    result = tokens.copy()

    for annotation in reversed(annotations):
        if annotation["error_type"] == "noop":
            continue

        start = annotation["start"]
        end = annotation["end"]
        correction = annotation["correction"]

        replacement = correction.split() if correction else []

        result[start:end] = replacement

    return result


def build_dataset(data):
    dataset = []

    for index, item in enumerate(data):
        source_tokens = item["source"].split()

        target_tokens = apply_edits(
            source_tokens,
            item["annotations"]
        )

        source = detokenizer.detokenize(source_tokens)
        target = detokenizer.detokenize(target_tokens)

        if not target.strip():
            print("EMPTY TARGET")
            print("M2 INDEX:", index)
            print("SOURCE:", source)
            print("RAW SOURCE:", item["source"])
            print("ANNOTATIONS:", item["annotations"])
            print("-" * 80)
            continue

        dataset.append({
            "source": source,
            "target": target,
        })

    return dataset


def save_jsonl(dataset, output_file):
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for item in dataset:
            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                ) + "\n"
            )


def main():
    if len(sys.argv) != 2:
        print("Usage:")
        print("python grammar/scripts/m2_to_dataset.py train")
        print("python grammar/scripts/m2_to_dataset.py dev")
        return

    split = sys.argv[1]

    files = {
        "train": (
            "grammar/data/raw/ABC.train.gold.bea19.m2",
            "grammar/data/processed/train.jsonl",
        ),
        "dev": (
            "grammar/data/raw/ABCN.dev.gold.bea19.m2",
            "grammar/data/processed/dev.jsonl",
        ),
    }

    if split not in files:
        print(f"Unknown split: {split}")
        return

    input_path, output_path = files[split]

    data = parse_m2(Path(input_path))

    dataset = build_dataset(data)

    save_jsonl(
        dataset,
        Path(output_path)
    )

    print(f"Split: {split}")
    print(f"Input sentences: {len(data)}")
    print(f"Output samples: {len(dataset)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()