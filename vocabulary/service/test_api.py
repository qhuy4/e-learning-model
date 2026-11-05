"""Tests for the Vocabulary Assessment API (Phase 2)."""
import os
import tempfile

from fastapi.testclient import TestClient

os.environ["VOCAB_RESPONSES_LOG"] = os.path.join(
    tempfile.gettempdir(), "vocab_test_responses.jsonl")

from app import BY_BAND, ITEMS, LEVELS, app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_items"] == 72


def test_meta_non_leaking():
    body = client.get("/meta").json()
    assert "band_counts" in body and "model_agreement_rate" in body
    assert "items" not in body


def test_form_structure_and_no_leakage():
    r = client.get("/form", params={"seed": 123})
    assert r.status_code == 200
    body = r.json()
    assert body["form_seed"] == 123
    items = body["items"]
    assert len(items) == 30
    ids = [i["item_id"] for i in items]
    assert len(set(ids)) == 30
    for i in items:
        assert "_______" in i["question"]
        assert len(i["options"]) == 4 and len(set(i["options"])) == 4
        for hidden in ("cefr", "answer", "correct_index", "lemma", "pos", "context"):
            assert hidden not in i


def test_form_deterministic_for_seed():
    a = client.get("/form", params={"seed": 7}).json()["items"]
    b = client.get("/form", params={"seed": 7}).json()["items"]
    assert [i["item_id"] for i in a] == [i["item_id"] for i in b]
    c = client.get("/form", params={"seed": 8}).json()["items"]
    assert [i["item_id"] for i in a] != [i["item_id"] for i in c]


def test_form_covers_all_bands():
    items = client.get("/form", params={"seed": 42}).json()["items"]
    bands = [ITEMS[i["item_id"]]["cefr"] for i in items]
    for b in LEVELS:
        assert bands.count(b) == 5


def test_score_all_correct():
    responses = [{"item_id": it["item_id"], "answer": it["answer"]}
                 for it in ITEMS.values()]
    r = client.post("/score", json={"responses": responses})
    assert r.status_code == 200
    body = r.json()
    assert body["raw_score"] == 72
    assert body["provisional_band"] == "C2"
    assert body["calibrated"] is False
    assert all(p["correct"] == p["total"] for p in body["per_band"])


def test_score_all_wrong():
    responses = []
    for it in ITEMS.values():
        wrong = next(o for o in it["options"] if o != it["answer"])
        responses.append({"item_id": it["item_id"], "answer": wrong})
    r = client.post("/score", json={"responses": responses})
    body = r.json()
    assert body["raw_score"] == 0
    assert body["provisional_band"] == "pre-A1"


def test_score_provisional_band_rule():
    responses = []
    for it in ITEMS.values():
        band_idx = LEVELS.index(it["cefr"])
        if band_idx <= 1:                 # A1, A2 -> mostly correct (5 and 4)
            n_correct = 5 if band_idx == 0 else 4
            same_band = [x for x in ITEMS.values() if x["cefr"] == it["cefr"]]
            pos_in_band = same_band.index(it)
            correct = pos_in_band < n_correct
        else:
            correct = False
        if correct:
            responses.append({"item_id": it["item_id"], "answer": it["answer"]})
        else:
            wrong = next(o for o in it["options"] if o != it["answer"])
            responses.append({"item_id": it["item_id"], "answer": wrong})
    r = client.post("/score", json={"responses": responses})
    body = r.json()
    assert body["per_band"][0]["correct"] == 5
    assert body["per_band"][1]["correct"] == 4
    assert body["provisional_band"] == "A2"


def test_score_unknown_item_422():
    r = client.post("/score", json={"responses": [{"item_id": "NOPE-01",
                                                    "answer": "x"}]})
    assert r.status_code == 422


def test_score_answer_not_in_options_422():
    it = next(iter(ITEMS.values()))
    r = client.post("/score", json={"responses": [{"item_id": it["item_id"],
                                                    "answer": "zzzzz"}]})
    assert r.status_code == 422


def test_score_duplicate_item_422():
    it = next(iter(ITEMS.values()))
    r = client.post("/score", json={"responses": [
        {"item_id": it["item_id"], "answer": it["answer"]},
        {"item_id": it["item_id"], "answer": it["answer"]}]})
    assert r.status_code == 422


def test_student_logging():
    log = os.environ["VOCAB_RESPONSES_LOG"]
    if os.path.exists(log):
        os.remove(log)
    it = next(iter(ITEMS.values()))
    r = client.post("/score", json={"student": "s-test-1", "form_seed": 1,
                                    "responses": [{"item_id": it["item_id"],
                                                   "answer": it["answer"]}]})
    assert r.status_code == 200
    with open(log, encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    assert len(lines) == 1
    assert '"student": "s-test-1"' in lines[0]


def test_quiz_route():
    r = client.get("/quiz")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Vocabulary Quiz" in r.text
    assert "submitQuiz" in r.text


def _write_calibration(tmp_path):
    import json as _json
    items = {it["item_id"]: {"b": round((LEVELS.index(it["cefr"]) - 2.5) * 1.5, 4),
                             "se": 1.0, "n": 10}
             for it in ITEMS.values()}
    cal = {"valid": True, "model": "rasch-1pl-jmle", "n_respondents": 50,
           "data_kind": "fixture", "created_at": "test",
           "cuts": [-3.0, -1.5, 0.0, 1.5, 3.0], "items": items, "persons": {}}
    path = tmp_path / "cal.json"
    path.write_text(_json.dumps(cal), encoding="utf-8")
    return path


def test_score_calibrated_high_ability(tmp_path):
    path = _write_calibration(tmp_path)
    os.environ["VOCAB_RASCH_PATH"] = str(path)
    try:
        responses = [{"item_id": it["item_id"], "answer": it["answer"]}
                     for it in ITEMS.values()]
        body = client.post("/score", json={"responses": responses}).json()
        assert body["band_source"] == "rasch"
        assert body["calibrated"] is True
        assert body["band"] == "C2"
        assert body["ability"]["theta"] is not None
        assert body["calibration"]["data_kind"] == "fixture"
        assert body["provisional_band"] == "C2"
    finally:
        del os.environ["VOCAB_RASCH_PATH"]


def test_score_calibrated_low_ability(tmp_path):
    path = _write_calibration(tmp_path)
    os.environ["VOCAB_RASCH_PATH"] = str(path)
    try:
        responses = []
        for it in ITEMS.values():
            if it["cefr"] == "A1":
                responses.append({"item_id": it["item_id"], "answer": it["answer"]})
            else:
                wrong = next(o for o in it["options"] if o != it["answer"])
                responses.append({"item_id": it["item_id"], "answer": wrong})
        body = client.post("/score", json={"responses": responses}).json()
        assert body["band_source"] == "rasch"
        assert body["band"] == "A1"
        assert body["ability"]["theta"] < -3.0
    finally:
        del os.environ["VOCAB_RASCH_PATH"]
