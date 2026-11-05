"""Tests for the free-text secondary signal (Phase 4)."""
import json
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

from app import app
from freetext import analyze, lemmatize
from model_infer import _fake_predictor

client = TestClient(app)

LONG_TEXT = ("My grandfather usually grows beautiful vegetables in his small "
             "garden behind the house every spring, and the children help him "
             "water the plants after school.")
FUNCTION_ONLY = ("the of and to in for on with at from this that it is are was "
                 "were be been being as by or but if then so we you they he "
                 "she my your his her their our its")


def test_lemmatize_rules():
    assert lemmatize("children") == "child"
    assert lemmatize("walked") == "walk"
    assert lemmatize("making") == "make"
    assert lemmatize("stopped") == "stop"
    assert lemmatize("running") in ("run", "running")
    assert lemmatize("happier") == "happy"
    assert lemmatize("cats") == "cat"
    assert lemmatize("studies") == "study"
    assert lemmatize("the") == "the"
    assert lemmatize("went") == "go"
    assert lemmatize("xyzzyqqq") is None


def test_analyze_fake_structure():
    predict = _fake_predictor()
    res = analyze(LONG_TEXT, predict)
    assert res["band"] in ["A1", "A2", "B1", "B2", "C1", "C2"] or res["band"] is None
    assert res["band_source"] == "freetext-model"
    assert 0.0 <= res["coverage"] <= 1.0
    assert sum(res["distribution"].values()) == res["analyzed_tokens"]
    assert len(res["top_words"]) <= 5
    if res["band"] is not None:
        idx = ["A1", "A2", "B1", "B2", "C1", "C2"].index(res["band"])
        assert idx == max(0, min(5, round(res["mean_level"])))
    assert res["known_tokens"] + 0 <= res["total_tokens"]
    assert res["function_words_excluded"] >= 1


def test_analyze_fake_deterministic():
    predict = _fake_predictor()
    a = analyze(LONG_TEXT, predict)
    b = analyze(LONG_TEXT, predict)
    assert a["band"] == b["band"]
    assert a["mean_level"] == b["mean_level"]
    assert a["distribution"] == b["distribution"]


def test_analyze_function_words_only():
    res = analyze(FUNCTION_ONLY, _fake_predictor())
    assert res["analyzed_tokens"] == 0
    assert res["band"] is None
    assert res["low_confidence"] is True
    assert res["note"] == "no analyzable content words found"


def test_analyze_low_confidence_short():
    res = analyze("The cat sat on the mat near a small red cup.", _fake_predictor())
    assert res["low_confidence"] is True


def test_endpoint_fake_mode():
    os.environ["VOCAB_FT_FAKE"] = "1"
    log = os.path.join(tempfile.gettempdir(), "vocab_ft_test.jsonl")
    if os.path.exists(log):
        os.remove(log)
    os.environ["VOCAB_FREETEXT_LOG"] = log
    try:
        r = client.post("/free-text", json={"student": "ft-1", "text": LONG_TEXT})
        assert r.status_code == 200
        body = r.json()
        assert body["analyzed_tokens"] > 0
        assert "band" in body and "coverage" in body
        with open(log, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 1
        assert json.loads(lines[0])["student"] == "ft-1"
    finally:
        os.environ.pop("VOCAB_FT_FAKE", None)
        os.environ.pop("VOCAB_FREETEXT_LOG", None)


def test_endpoint_text_too_short():
    r = client.post("/free-text", json={"text": "too short"})
    assert r.status_code == 422


def test_endpoint_text_too_long():
    r = client.post("/free-text", json={"text": "x" * 6001})
    assert r.status_code == 422


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "..",
                                    "models", "cefr-distilroberta")),
    reason="trained model not present")
def test_endpoint_real_model():
    os.environ.pop("VOCAB_FT_FAKE", None)
    text = ("The politician elaborated comprehensive strategies regarding "
            "parliamentary reform during the committee session yesterday.")
    r = client.post("/free-text", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["band"] in ["A1", "A2", "B1", "B2", "C1", "C2", None]
    assert body["analyzed_tokens"] >= 3
    assert 0.0 <= body["coverage"] <= 1.0
    assert "distilroberta" in body["method"]
