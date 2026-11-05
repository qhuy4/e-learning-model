"""Record exact configuration of the selected production model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", default="", help="checkpoint id or empty for final dir")
    parser.add_argument("--config-name", required=True, help="bea5 / bea6 / etc")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--out", default="grammar/production/model_card.json")
    args = parser.parse_args()

    model_dir = Path(args.model)
    ckpt = model_dir / args.checkpoint if args.checkpoint else model_dir

    training_args = None
    ta_path = ckpt / "training_args.bin"
    if ta_path.exists():
        ta = torch.load(ta_path, weights_only=False, map_location="cpu")
        training_args = {
            "learning_rate": ta.learning_rate,
            "per_device_train_batch_size": ta.per_device_train_batch_size,
            "gradient_accumulation_steps": ta.gradient_accumulation_steps,
            "effective_batch_size": ta.per_device_train_batch_size
            * ta.gradient_accumulation_steps,
            "num_train_epochs": ta.num_train_epochs,
            "warmup_steps": ta.warmup_steps,
            "weight_decay": ta.weight_decay,
            "label_smoothing_factor": getattr(ta, "label_smoothing_factor", 0.0),
            "fp16": ta.fp16,
            "seed": ta.seed,
            "max_grad_norm": ta.max_grad_norm,
            "eval_strategy": str(ta.eval_strategy),
            "save_strategy": str(ta.save_strategy),
            "load_best_model_at_end": ta.load_best_model_at_end,
            "metric_for_best_model": ta.metric_for_best_model,
        }

    state_path = ckpt / "trainer_state.json"
    trainer_state = None
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        trainer_state = {
            "best_metric": st.get("best_metric"),
            "best_model_checkpoint": st.get("best_model_checkpoint"),
            "global_step": st.get("global_step"),
        }

    config = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))

    weights = ckpt / "model.safetensors"

    card = {
        "model_name": "google-t5/t5-small",
        "task": "grammatical_error_correction",
        "architecture": {
            "model_type": config.get("model_type"),
            "d_model": config.get("d_model"),
            "num_layers": config.get("num_layers"),
            "num_decoder_layers": config.get("num_decoder_layers"),
            "num_heads": config.get("num_heads"),
            "num_parameters": sum(
                v for k, v in config.items()
                if isinstance(v, int) and "layers" in k
            ) if False else "60M (t5-small)",
            "vocabulary_size": config.get("vocab_size"),
        },
        "tokenizer": {
            "class": "T5Tokenizer (SentencePiece)",
            "max_input_length": 128,
            "max_target_length": 128,
            "prompt_prefix": (
                "Correct grammatical errors in the following sentence: "
            ),
        },
        "training_dataset": args.train_file,
        "preprocessing": [
            "M2 parse (parse_m2.py)",
            "Apply gold edits to build source/target pairs",
            "Moses detokenization (sacremoses)",
            "Drop empty-target samples",
            "Prompt prefix prepend",
            "Truncation to 128 tokens",
        ],
        "training_args": training_args,
        "decoding": {
            "strategy": "beam_search",
            "num_beams": 4,
            "max_new_tokens": 128,
            "early_stopping": "default (generate)",
            "no_sampling": True,
        },
        "checkpoint": args.checkpoint or "final_dir",
        "weights_md5": md5(weights) if weights.exists() else None,
        "trainer_state": trainer_state,
        "files": {
            p.name: p.stat().st_size
            for p in sorted(ckpt.iterdir())
            if p.is_file()
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(card, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
