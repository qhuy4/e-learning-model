import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .changes import Change, DiffResult, diff_words, protected_values, NUMBER_RE, URL_RE
from .config import settings


@dataclass
class ModelOutput:
    prediction: str
    confidence: float
    token_confidences: list
    gen_time_ms: float


class GECModel:
    def __init__(self, model_path: Path = None, device: str = None):
        self.model_path = Path(model_path or settings.model_path)
        self.device = self._resolve_device(device or settings.device)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(self.model_path)
        )
        self.model.to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    @torch.no_grad()
    def generate(self, text: str) -> ModelOutput:
        prompt = settings.prompt_prefix + text
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_input_tokens,
        ).to(self.device)

        t0 = time.perf_counter()
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=settings.max_new_tokens,
            num_beams=settings.num_beams,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        gen_time_ms = (time.perf_counter() - t0) * 1000

        sequences = outputs.sequences
        prediction = self.tokenizer.decode(
            sequences[0], skip_special_tokens=True
        )

        # Per-token confidence: softmax of step scores gathered at chosen ids
        token_confidences = []
        if outputs.scores:
            n_prompt = inputs["input_ids"].shape[1]
            gen_ids = sequences[0][n_prompt:]
            for step, (scores, tid) in enumerate(
                zip(outputs.scores, gen_ids)
            ):
                if tid == self.tokenizer.pad_token_id:
                    break
                probs = torch.softmax(scores[0], dim=-1)
                token_confidences.append(float(probs[tid]))
                if tid == self.tokenizer.eos_token_id:
                    break

        confidence = (
            sum(token_confidences) / len(token_confidences)
            if token_confidences
            else 1.0
        )

        return ModelOutput(
            prediction=prediction,
            confidence=confidence,
            token_confidences=token_confidences,
            gen_time_ms=gen_time_ms,
        )


def gate_changes(
    original: str,
    prediction: str,
    diff: DiffResult,
    confidence: float,
) -> tuple[bool, str, DiffResult]:
    """Conservative acceptance logic. Returns (accept_prediction, reason, diff)."""
    if prediction.strip() == original.strip():
        return False, "no_change", diff

    if not prediction.strip():
        return False, "empty_prediction", diff

    orig_tokens = original.split()
    n_orig = max(len(orig_tokens), 1)
    n_changed = sum(
        max(len(c.original.split()), len(c.corrected.split()), 1)
        for c in diff.accepted
    )
    change_ratio = n_changed / n_orig

    if change_ratio > settings.max_change_ratio:
        for c in diff.changes:
            c.accepted = False
            c.reject_reason = "change_ratio_exceeded"
        return False, "change_ratio_exceeded", diff

    orig_len = len(original.split())
    pred_len = len(prediction.split())
    if orig_len > 0:
        ratio = pred_len / max(orig_len, 1)
        if abs(ratio - 1.0) > settings.max_length_ratio_delta:
            return False, "length_ratio_exceeded", diff

    if confidence < settings.min_confidence:
        for c in diff.changes:
            c.accepted = False
            c.reject_reason = "low_confidence"
        return False, "low_confidence", diff

    protected = protected_values(original)
    for c in diff.changes:
        changed_vals = set()
        for tok in c.original.split():
            if URL_RE.fullmatch(tok) or NUMBER_RE.match(tok):
                changed_vals.add(tok.lower())
        if changed_vals and changed_vals <= protected:
            c.accepted = False
            c.reject_reason = "protected_token"

    if not diff.accepted:
        return False, "all_changes_rejected", diff

    return True, "accepted", diff
