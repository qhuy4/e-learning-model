import json
from pathlib import Path
import torch


DATASET_FILE = Path(
    "grammar/data/processed/train.jsonl"
)


def main():
    total = 0
    empty_source = 0
    empty_target = 0
    unchanged = 0

    with DATASET_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:
            item = json.loads(line)

            total += 1

            source = item["source"]
            target = item["target"]

            if not source.strip():
                empty_source += 1

            if not target.strip():
                empty_target += 1



            if source == target:
                unchanged += 1



    print(f"Total: {total}")
    print(f"Empty source: {empty_source}")
    print(f"Empty target: {empty_target}")
    print(f"Unchanged: {unchanged}")


if __name__ == "__main__":
    main()

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2), "GB")