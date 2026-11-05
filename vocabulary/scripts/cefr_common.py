"""Shared helpers for CEFR neural model training/eval."""
import json
import re
from pathlib import Path

import torch

LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
LEVEL_TO_ID = {l: i for i, l in enumerate(LEVELS)}
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
MAX_LEN = 128

_SINGLE = {}


def target_pattern(lemma: str) -> re.Pattern:
    if lemma in _SINGLE:
        return _SINGLE[lemma]
    parts = [p for p in re.split(r"[\s\-]+", lemma) if p]
    if len(parts) >= 2:
        pat = r"(?<![A-Za-z])" + r"[\s\-]+".join(re.escape(x) for x in parts) + r"(?![A-Za-z])"
    else:
        pat = r"(?<![A-Za-z])" + re.escape(lemma) + r"(?![A-Za-z])"
    _SINGLE[lemma] = re.compile(pat, re.IGNORECASE)
    return _SINGLE[lemma]


def mark_target(lemma: str, context: str) -> str:
    """Wrap first occurrence of the target in double quotes."""
    m = target_pattern(lemma).search(context)
    if not m:
        return context
    return context[:m.start()] + '"' + m.group() + '"' + context[m.end():]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, records, tokenizer):
        self.items = []
        for r in records:
            text_a = f"{r['lemma']} ({r['pos']})"
            text_b = mark_target(r["lemma"], r["context"]) if r.get("context") else None
            enc = tokenizer(text_a, text_pair=text_b, truncation=True,
                            max_length=MAX_LEN, padding=False)
            self.items.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": LEVEL_TO_ID[r["cefr"]],
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.empty(len(batch), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"])
        attention[i, :n] = torch.tensor(x["attention_mask"])
        labels[i] = x["labels"]
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


def macro_f1_and_acc(gold, pred):
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    f1s = []
    per_class = {}
    for i, label in enumerate(LEVELS):
        tp = sum(1 for g, p in zip(gold, pred) if g == i and p == i)
        fp = sum(1 for g, p in zip(gold, pred) if g != i and p == i)
        fn = sum(1 for g, p in zip(gold, pred) if g == i and p != i)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[label] = {"precision": round(prec, 4), "recall": round(rec, 4),
                            "f1": round(f1, 4),
                            "support": sum(1 for g in gold if g == i)}
    within1 = sum(1 for g, p in zip(gold, pred) if abs(g - p) <= 1) / len(gold)
    return {"n": len(gold), "accuracy": round(acc, 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4),
            "within_one_level_accuracy": round(within1, 4),
            "per_class": per_class}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    gold, pred = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        pred.extend(logits.argmax(-1).cpu().tolist())
        gold.extend(batch["labels"].cpu().tolist())
    return macro_f1_and_acc(gold, pred), gold, pred


def make_loader(dataset, batch_size, pad_id, shuffle, seed=42):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda b: collate(b, pad_id),
        generator=gen if shuffle else None, num_workers=0)
