from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)
from datasets import load_dataset


MODEL_PATH = "grammar/models/t5-small-test-v2"
DATASET_PATH = "grammar/data/processed/train.jsonl"


def main():
    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH
    )

    print("Loading dataset...")

    dataset = load_dataset(
        "json",
        data_files=DATASET_PATH,
    )

    samples = dataset["train"].select(range(100))

    correct = 0
    total = 0

    for item in samples:
        source = item["source"]
        target = item["target"]

        # PHẢI giống prompt lúc training
        text = f"Fix grammatical errors: {source}"

        inputs = tokenizer(
            text,
            return_tensors="pt",
        )

        outputs = model.generate(
            **inputs,
            max_length=128,
        )

        prediction = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        if prediction.strip() == target.strip():
            correct += 1

        total += 1

        print("-" * 60)
        print("SOURCE :")
        print(source)

        print("TARGET :")
        print(target)

        print("PREDICT:")
        print(prediction)

    print("=" * 60)
    print(f"Exact match: {correct}/{total}")
    print(f"Accuracy: {correct / total:.2%}")


if __name__ == "__main__":
    main()