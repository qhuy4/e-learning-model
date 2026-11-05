#!/usr/bin/env python3
"""Phase 1: fine-tune DistilRoBERTa for 6-class CEFR word-in-context classification.

Model selection: dev context-mode macro-F1 (tie -> word-only macro-F1).
Keeps the machine awake while running (SetThreadExecutionState).
Saves best model to vocabulary/models/cefr-distilroberta.
"""
import ctypes
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cefr_common import (LEVELS, TextDataset, evaluate, load_jsonl, make_loader)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "cefr-distilroberta"
BASE = "distilroberta-base"

BATCH = 32
EPOCHS = 3
LR = 2e-5
WARMUP = 0.06
WEIGHT_DECAY = 0.01
SEED = 42

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040


def keep_awake(on: bool):
    state = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if on else ES_CONTINUOUS
    ctypes.windll.kernel32.SetThreadExecutionState(state)


def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    keep_awake(True)
    try:
        set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"device={device} torch={torch.__version__}", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE, num_labels=len(LEVELS)).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"model params: {n_params/1e6:.1f}M", flush=True)

        train_recs = load_jsonl(PROC / "contexts_train.jsonl")
        dev_ctx_recs = load_jsonl(PROC / "contexts_dev.jsonl")
        dev_rows = [r for r in load_jsonl(PROC / "dataset_all.jsonl") if r["split"] == "dev"]
        dev_word_recs = [{**r, "context": None} for r in dev_rows]

        train_ds = TextDataset(train_recs, tokenizer)
        dev_ctx_ds = TextDataset(dev_ctx_recs, tokenizer)
        dev_word_ds = TextDataset(dev_word_recs, tokenizer)
        print(f"train examples={len(train_ds)} dev_ctx={len(dev_ctx_ds)} "
              f"dev_word={len(dev_word_ds)}", flush=True)

        train_loader = make_loader(train_ds, BATCH, tokenizer.pad_token_id, shuffle=True)
        dev_ctx_loader = make_loader(dev_ctx_ds, BATCH * 2, tokenizer.pad_token_id, shuffle=False)
        dev_word_loader = make_loader(dev_word_ds, BATCH * 2, tokenizer.pad_token_id, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = len(train_loader) * EPOCHS
        warmup_steps = int(total_steps * WARMUP)
        try:
            from transformers.optimization import get_linear_schedule_with_warmup
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        except ImportError:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda s: min(1.0, (s + 1) / max(1, warmup_steps))
                if s < warmup_steps else max(0.0, (total_steps - s) / max(1, total_steps - warmup_steps)))

        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
        use_amp = device == "cuda"

        log = []
        best = {"score": -1.0, "epoch": -1}
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            t0 = time.time()
            running, steps = 0.0, 0
            for step, batch in enumerate(train_loader, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        loss = model(**batch).loss
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss = model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                running += loss.item()
                steps += 1
                if step % 100 == 0 or step == len(train_loader):
                    el = time.time() - t0
                    print(f"  ep{epoch} step {step}/{len(train_loader)} "
                          f"loss={running/steps:.4f} {steps/el:.2f} it/s", flush=True)
                    if running / steps != running / steps:
                        raise RuntimeError("NaN loss — rerun with AMP disabled")
            train_loss = running / steps

            dev_ctx, _, _ = evaluate(model, dev_ctx_loader, device)
            dev_word, _, _ = evaluate(model, dev_word_loader, device)
            score = dev_ctx["macro_f1"]
            entry = {"epoch": epoch, "train_loss": round(train_loss, 4),
                     "minutes": round((time.time() - t0) / 60, 2),
                     "dev_context": dev_ctx, "dev_word_only": dev_word}
            log.append(entry)
            print(f"EPOCH {epoch}: loss={train_loss:.4f} ({entry['minutes']} min) | "
                  f"dev ctx acc={dev_ctx['accuracy']:.4f} f1={dev_ctx['macro_f1']:.4f} | "
                  f"dev word acc={dev_word['accuracy']:.4f} f1={dev_word['macro_f1']:.4f}",
                  flush=True)

            if score > best["score"]:
                best = {"score": score, "epoch": epoch}
                model.save_pretrained(MODEL_DIR)
                tokenizer.save_pretrained(MODEL_DIR)
                print(f"  -> saved best (dev ctx f1={score:.4f})", flush=True)

        (ROOT / "logs").mkdir(exist_ok=True)
        summary = {"base_model": BASE, "batch": BATCH, "epochs": EPOCHS, "lr": LR,
                   "warmup": WARMUP, "weight_decay": WEIGHT_DECAY, "seed": SEED,
                   "max_len": 128, "selection": "dev context-mode macro-F1",
                   "best": best, "log": log,
                   "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (ROOT / "logs" / "training_log.json").write_text(json.dumps(summary, indent=2),
                                                         encoding="utf-8")
        print(f"DONE best={best}", flush=True)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
