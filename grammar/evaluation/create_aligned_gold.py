from pathlib import Path


GOLD_M2 = Path("grammar/data/raw/ABCN.dev.gold.bea19.m2")
OUTPUT_M2 = Path("grammar/data/processed/dev_gold_aligned.m2")

SKIP_INDEXES = {1409, 1573}


def parse_m2_blocks(path):
    text = path.read_text(encoding="utf-8")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # ERRANT also separates M2 sentences by blank lines
    raw_blocks = text.strip().split("\n\n")

    blocks = []

    for block in raw_blocks:
        lines = block.splitlines()

        if not lines:
            continue

        if not lines[0].startswith("S "):
            raise ValueError(
                f"Invalid M2 block: first line is not S:\n{lines[0]}"
            )

        for line in lines[1:]:
            if line and not line.startswith("A "):
                raise ValueError(
                    f"Invalid M2 annotation line:\n{line}"
                )

        blocks.append(lines)

    return blocks


def main():
    blocks = parse_m2_blocks(GOLD_M2)

    print(f"Input blocks: {len(blocks)}")

    aligned_blocks = []

    for index, block in enumerate(blocks):
        if index in SKIP_INDEXES:
            print(f"SKIP block: {index}")
            print(block[0])
            print("-" * 80)
            continue

        aligned_blocks.append(block)

    print(f"Skipped: {len(blocks) - len(aligned_blocks)}")
    print(f"Output blocks: {len(aligned_blocks)}")

    if len(aligned_blocks) != 4382:
        raise RuntimeError(
            f"Expected 4382 blocks, got {len(aligned_blocks)}"
        )

    with OUTPUT_M2.open("w", encoding="utf-8", newline="\n") as f:
        for block in aligned_blocks:
            f.write("\n".join(block))
            f.write("\n\n")

    print(f"Saved to: {OUTPUT_M2}")


if __name__ == "__main__":
    main()