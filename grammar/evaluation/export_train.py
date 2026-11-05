import json
from pathlib import Path

INPUT_FILE = Path("grammar/data/processed/train.jsonl")
OUTPUT_DIR = Path("grammar/data/processed")

ORIG_FILE = OUTPUT_DIR / "train.orig.txt"
COR_FILE = OUTPUT_DIR / "train.cor.txt"


def main():
    sources = []
    targets = []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            sources.append(item["source"].strip())
            targets.append(item["target"].strip())

    with open(ORIG_FILE, "w", encoding="utf-8") as f:
        for text in sources:
            f.write(text + "\n")

    with open(COR_FILE, "w", encoding="utf-8") as f:
        for text in targets:
            f.write(text + "\n")

    print(f"Exported {len(sources)} samples")
    print(f"Original : {ORIG_FILE}")
    print(f"Corrected: {COR_FILE}")


if __name__ == "__main__":
    main()