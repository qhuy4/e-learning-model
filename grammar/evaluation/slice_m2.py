import json
from pathlib import Path


DEV_JSONL = Path("grammar/data/processed/dev.jsonl")
GOLD_M2 = Path("grammar/data/raw/ABCN.dev.gold.bea19.m2")
OUTPUT_M2 = Path("grammar/data/processed/dev_gold_aligned.m2")


def load_dev_sources():
    sources = []

    with DEV_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            sources.append(item["source"].strip())

    return sources


def parse_m2_blocks(path):
    blocks = []
    current = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if line.startswith("S "):
                if current:
                    blocks.append(current)
                current = [line]

            elif current:
                current.append(line)

        if current:
            blocks.append(current)

    return blocks


def get_source(block):
    for line in block:
        if line.startswith("S "):
            return line[2:].strip()
    return ""


def main():
    dev_sources = load_dev_sources()
    gold_blocks = parse_m2_blocks(GOLD_M2)

    print(f"Dev JSONL: {len(dev_sources)}")
    print(f"Gold M2 blocks: {len(gold_blocks)}")

    aligned_blocks = []

    dev_index = 0

    for gold_index, block in enumerate(gold_blocks):
        gold_source = get_source(block)

        if dev_index >= len(dev_sources):
            break

        expected_source = dev_sources[dev_index]

        if gold_source == expected_source:
            aligned_blocks.append(block)
            dev_index += 1
        else:
            print(f"SKIP GOLD BLOCK: {gold_index}")
            print("GOLD :", gold_source)
            print("DEV  :", expected_source)
            print("-" * 80)

    if dev_index != len(dev_sources):
        raise RuntimeError(
            f"Alignment failed: matched {dev_index}/{len(dev_sources)} dev samples"
        )

    with OUTPUT_M2.open("w", encoding="utf-8") as f:
        for block in aligned_blocks:
            for line in block:
                f.write(line + "\n")
            f.write("\n")

    print(f"Aligned blocks: {len(aligned_blocks)}")
    print(f"Saved to: {OUTPUT_M2}")


if __name__ == "__main__":
    main()