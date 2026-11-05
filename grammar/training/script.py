from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "google-t5/t5-small"

TRAIN_FILE = (
    "grammar/data/processed/train_balanced.jsonl"
)

DEV_FILE = (
    "grammar/data/processed/dev.jsonl"
)

OUTPUT_DIR = ("grammar/models/t5-small-bea5")


def main():
    print("Loading dataset...")

    dataset = load_dataset(
        "json",
        data_files={
            "train": TRAIN_FILE,
            "validation": DEV_FILE,
        },
    )

    # Chỉ dùng 100 samples để test pipeline
    # dataset["train"] = dataset["train"].select(
    #     range(100)
    # )

    # print(dataset)

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Loading model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    def tokenize_function(examples):
        inputs = [
            f"Correct grammatical errors in the following sentence: {text}"
            for text in examples["source"]
        ]

        model_inputs = tokenizer(
            inputs,
            max_length=128,
            truncation=True,
        )

        labels = tokenizer(
            text_target=examples["target"],
            max_length=128,
            truncation=True,
        )

        model_inputs["labels"] = labels["input_ids"]

        return model_inputs

    print("Tokenizing...")

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=[
            "source",
            "target",
        ],
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,
        learning_rate=1e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        fp16=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    print("Start training...")

    trainer.train()

    print("Training finished!")

    Path(OUTPUT_DIR).mkdir(
        parents=True,
        exist_ok=True
    )

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
