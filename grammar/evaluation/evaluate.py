import json
import sys
from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)


MODEL_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "grammar/models/t5-small-bea6"
)

DEV_FILE = "grammar/data/processed/dev.jsonl"

OUTPUT_DIR = Path("grammar/data/processed")

PREDICTIONS_FILE = OUTPUT_DIR / "dev_predictions.jsonl"
ORIG_FILE = OUTPUT_DIR / "dev.orig.txt"
PRED_FILE = OUTPUT_DIR / "dev.pred.txt"


def load_data(path):
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            data.append(json.loads(line))

    return data


def main():

    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH
    )

    print("Loading dev dataset...")

    data = load_data(DEV_FILE)

    # Tạm thời chỉ evaluate 100 câu

    results = []

    for i, item in enumerate(data):

        source = item["source"]
        target = item["target"]

        prompt = (
            f"Correct grammatical errors in the following sentence: {source}"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )

        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=4
        )

        prediction = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        results.append({
            "source": source,
            "target": target,
            "prediction": prediction,
        })

        print(f"[{i + 1}/{len(data)}]")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 1. JSONL
    # --------------------------------------------------

    with open(
        PREDICTIONS_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        for item in results:

            f.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                )
                + "\n"
            )

    # --------------------------------------------------
    # 2. Original text
    # --------------------------------------------------

    with open(
        ORIG_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        for item in results:

            f.write(
                item["source"].strip()
                + "\n"
            )

    # --------------------------------------------------
    # 3. Prediction text
    # --------------------------------------------------

    with open(
        PRED_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        for item in results:

            f.write(
                item["prediction"].strip()
                + "\n"
            )

    print()
    print("Evaluation completed.")
    print(f"Predictions : {PREDICTIONS_FILE}")
    print(f"Original    : {ORIG_FILE}")
    print(f"Prediction  : {PRED_FILE}")


if __name__ == "__main__":
    main()