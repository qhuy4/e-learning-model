import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

# Configs keyed by winning version, filled from recorded training_args.bin
CONFIGS = {
    "bea4": {
        "train_file": "grammar/data/processed/train.jsonl",
        "lr": 1e-4,
        "warmup": 0,
        "weight_decay": 0.0,
        "label_smoothing": 0.0,
        "epochs": 5,
    },
    "bea5": {
        "train_file": "grammar/data/processed/train_balanced.jsonl",
        "lr": 1e-4,
        "warmup": 0,
        "weight_decay": 0.0,
        "label_smoothing": 0.0,
        "epochs": 5,
    },
    "bea6": {
        "train_file": "grammar/data/processed/train_v6.jsonl",
        "lr": 5e-4,
        "warmup": 500,
        "weight_decay": 0.01,
        "label_smoothing": 0.05,
        "epochs": 5,
    },
    "bea3": {
        "train_file": "grammar/data/processed/train.jsonl",
        "lr": 1e-4,
        "warmup": 0,
        "weight_decay": 0.0,
        "label_smoothing": 0.0,
        "epochs": 3,
    },
}

MODEL_NAME = "google-t5/t5-small"
DEV_FILE = "grammar/data/processed/dev.jsonl"
OUTPUT_DIR = "grammar/models/gec-production"

PROMPT = "Correct grammatical errors in the following sentence: "


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint in output-dir")
    args = parser.parse_args()

    cfg = dict(CONFIGS[args.config])
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.epochs:
        cfg["epochs"] = args.epochs

    print(f"Config: {args.config}")
    print(f"Train : {cfg['train_file']}")
    print(f"Output: {args.output_dir}")

    dataset = load_dataset(
        "json",
        data_files={"train": cfg["train_file"], "validation": DEV_FILE},
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        inputs = [PROMPT + t for t in examples["source"]]
        model_inputs = tokenizer(
            inputs, max_length=128, truncation=True
        )
        labels = tokenizer(
            text_target=examples["target"],
            max_length=128,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["source", "target"],
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=cfg["epochs"],
        learning_rate=cfg["lr"],
        warmup_steps=cfg["warmup"],
        weight_decay=cfg["weight_decay"],
        label_smoothing_factor=cfg["label_smoothing"],
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    resume = None
    if args.resume:
        ckpts = sorted(
            Path(args.output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[1]),
        )
        if ckpts:
            resume = str(ckpts[-1])
            print(f"Resuming from: {resume}")

    print("Start training...")
    trainer.train(resume_from_checkpoint=resume)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
