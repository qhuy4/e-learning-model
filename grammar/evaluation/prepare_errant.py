import json


INPUT_FILE = "grammar/data/processed/dev_predictions.jsonl"

ORIG_FILE = "grammar/data/processed/dev.orig.txt"
PRED_FILE = "grammar/data/processed/dev.pred.txt"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    with open(ORIG_FILE, "w", encoding="utf-8") as orig:
        with open(PRED_FILE, "w", encoding="utf-8") as pred:

            for item in data:
                orig.write(
                    item["source"].strip() + "\n"
                )

                pred.write(
                    item["prediction"].strip() + "\n"
                )

    print(f"Original: {ORIG_FILE}")
    print(f"Prediction: {PRED_FILE}")
    print(f"Sentences: {len(data)}")


if __name__ == "__main__":
    main()