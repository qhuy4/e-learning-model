"""Lazy predictor for the free-text endpoint.

- Real: loads the Phase-1 DistilRoBERTa on first call (thread-safe, cached).
- Fake (VOCAB_FT_FAKE=1): gold one-hot from dataset labels — deterministic,
  used by tests; no torch import.
"""
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
_state = {"predict": None}
_lock = threading.Lock()


def _fake_predictor():
    rows = {}
    with (ROOT / "data/processed/dataset_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[(r["lemma"], r["pos"])] = LEVELS.index(r["cefr"])

    def predict(inputs):
        out = []
        for inp in inputs:
            v = [0.0] * 6
            v[rows.get((inp["lemma"], inp["pos"]), 3)] = 1.0
            out.append(v)
        return out

    return predict


def _real_predictor():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(os.environ.get(
        "VOCAB_MODEL_DIR", ROOT / "models" / "cefr-distilroberta"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    def predict(inputs):
        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), 64):
                batch = inputs[start:start + 64]
                enc = tokenizer(
                    [f"{i['lemma']} ({i['pos']})" for i in batch],
                    text_pair=[i["context"] for i in batch],
                    truncation=True, max_length=128, padding=True,
                    return_tensors="pt").to(device)
                probs = model(**enc).logits.softmax(-1).cpu().tolist()
                out.extend(probs)
        return out

    return predict


def get_predictor():
    if os.environ.get("VOCAB_FT_FAKE") == "1":
        return _fake_predictor()
    if _state["predict"] is None:
        with _lock:
            if _state["predict"] is None:
                _state["predict"] = _real_predictor()
    return _state["predict"]
