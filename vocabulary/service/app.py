#!/usr/bin/env python3
"""Vocabulary Assessment API — cloze gap-fill quiz (Phase 2 MVP).

Endpoints:
  GET  /health          service + bank status
  GET  /meta            non-leaking bank metadata (for FE)
  GET  /form?seed=      30-item form (5 per CEFR band), answers stripped
  POST /score           grade responses -> raw score + provisional band
                        (UNCALIBRATED band heuristic until pilot Rasch);
                        appends to responses log when `student` is provided.

Run: uvicorn app:app --port 8010  (from vocabulary/service)
"""
import json
import os
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rasch import band_from_theta, estimate_theta

ROOT = Path(__file__).resolve().parent.parent
BANK_PATH = ROOT / "data" / "processed" / "item_bank.json"
LEVELS = ["A1", "A2", "B1", "B2", "C1", "C2"]
FORM_SIZE_PER_BAND = 5
MIN_CORRECT_PER_BAND = 4          # provisional-band rule: highest band with >=4/5

HIDDEN_FIELDS = ("cefr", "lemma", "pos", "answer", "correct_index",
                 "context", "corpus", "split_of_lemma", "model_pred_band",
                 "model_agrees")

bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
ITEMS = {it["item_id"]: it for it in bank["items"]}
BY_BAND = defaultdict(list)
for _it in bank["items"]:
    BY_BAND[_it["cefr"]].append(_it)

app = FastAPI(title="Vocabulary Assessment API", version="0.2.0")


def responses_log_path() -> Path:
    p = Path(os.environ.get("VOCAB_RESPONSES_LOG", ROOT / "data" / "pilot" / "responses.jsonl"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_calibration():
    """Rasch calibration if present, valid, and readable; else None."""
    path = Path(os.environ.get("VOCAB_RASCH_PATH",
                               ROOT / "data" / "processed" / "rasch_calibration.json"))
    if not path.exists():
        return None
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not cal.get("valid"):
        return None
    return cal


class ResponseItem(BaseModel):
    item_id: str
    answer: str = Field(min_length=1, max_length=64)


class ScoreRequest(BaseModel):
    student: Optional[str] = Field(default=None, max_length=64)
    form_seed: Optional[int] = None
    responses: list[ResponseItem] = Field(min_length=1, max_length=100)


def sample_form(seed: int):
    rng = random.Random(seed)
    chosen = []
    for band in LEVELS:
        chosen.extend(rng.sample(BY_BAND[band], FORM_SIZE_PER_BAND))
    rng.shuffle(chosen)
    return chosen


@app.get("/health")
def health():
    return {"status": "ok", "bank_version": bank["meta"]["version"],
            "n_items": bank["meta"]["n_items"],
            "model_agreement_rate": bank["meta"]["model_agreement_rate"]}


@app.get("/meta")
def meta():
    m = dict(bank["meta"])
    return m


@app.get("/form")
def form(seed: Optional[int] = None):
    if seed is None:
        seed = random.randrange(10**9)
    items = sample_form(seed)
    return {
        "form_seed": seed,
        "instructions": "Fill in the blank with the best word. "
                        "Choose one option per question.",
        "items": [
            {"item_id": it["item_id"], "question": it["question"],
             "options": it["options"]}
            for it in items
        ],
    }


def provisional_band(per_band):
    """Highest band with >= MIN_CORRECT_PER_BAND correct (>=80%). UNTIL pilot
    Rasch calibration this is a transparent heuristic, not an IRT estimate."""
    for band in reversed(LEVELS):
        if per_band[band]["correct"] >= MIN_CORRECT_PER_BAND:
            return band
    return "pre-A1"


@app.get("/quiz")
def quiz():
    return FileResponse(Path(__file__).parent / "static" / "quiz.html")


@app.post("/score")
def score(req: ScoreRequest):
    seen = set()
    rows = []
    for r in req.responses:
        if r.item_id not in ITEMS:
            raise HTTPException(422, f"unknown item_id: {r.item_id}")
        if r.item_id in seen:
            raise HTTPException(422, f"duplicate item_id: {r.item_id}")
        seen.add(r.item_id)
        it = ITEMS[r.item_id]
        given = r.answer.strip().casefold()
        if given not in {o.casefold() for o in it["options"]}:
            raise HTTPException(422, f"answer not among options for {r.item_id}")
        correct = given == it["answer"].casefold()
        rows.append({"item_id": r.item_id, "cefr": it["cefr"],
                     "answer_given": given, "correct": correct})

    per_band = {b: {"correct": 0, "total": 0} for b in LEVELS}
    for row in rows:
        per_band[row["cefr"]]["total"] += 1
        if row["correct"]:
            per_band[row["cefr"]]["correct"] += 1
    raw = sum(1 for row in rows if row["correct"])
    band = provisional_band(per_band)

    cal = load_calibration()
    final_band, source, ability, cal_info = band, "provisional", None, None
    if cal:
        b_map = {iid: p["b"] for iid, p in cal["items"].items()}
        resp_map = {r["item_id"]: (1 if r["correct"] else 0) for r in rows}
        theta, se = estimate_theta(b_map, resp_map)
        if theta is not None:
            final_band = band_from_theta(theta, cal["cuts"])
            source = "rasch"
            ability = {"theta": theta, "se": se, "model": cal["model"]}
            cal_info = {"n_respondents": cal["n_respondents"],
                        "data_kind": cal.get("data_kind"),
                        "cuts": cal["cuts"],
                        "created_at": cal["created_at"]}

    if req.student:
        with responses_log_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "student": req.student, "form_seed": req.form_seed,
                "raw_score": raw, "total": len(rows),
                "provisional_band": band,
                "band": final_band, "band_source": source,
                "per_band": per_band, "items": rows,
            }, ensure_ascii=False) + "\n")

    return {
        "raw_score": raw,
        "total": len(rows),
        "per_band": [{"band": b, **per_band[b]} for b in LEVELS],
        "band": final_band,
        "band_source": source,
        "ability": ability,
        "calibration": cal_info,
        "provisional_band": band,
        "calibrated": source == "rasch",
        "note": ("provisional band = highest CEFR band with >=80% correct "
                 "until pilot Rasch (1PL) calibration" if source == "provisional"
                 else "band from Rasch ability estimate + calibrated cuts"),
    }


class FreeTextRequest(BaseModel):
    student: Optional[str] = Field(default=None, max_length=64)
    text: str = Field(min_length=80, max_length=6000)


@app.post("/free-text")
def free_text(req: FreeTextRequest):
    from freetext import analyze
    from model_infer import get_predictor

    result = analyze(req.text, get_predictor())
    if req.student:
        log = Path(os.environ.get("VOCAB_FREETEXT_LOG",
                   ROOT / "data" / "pilot" / "freetext.jsonl"))
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "student": req.student,
                "band": result.get("band"),
                "mean_level": result.get("mean_level"),
                "coverage": result.get("coverage"),
                "analyzed_tokens": result.get("analyzed_tokens"),
                "low_confidence": result.get("low_confidence"),
            }, ensure_ascii=False) + "\n")
    return result
