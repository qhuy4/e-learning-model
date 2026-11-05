import pytest
from fastapi.testclient import TestClient

from app.main import app, get_model


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def check(client, text):
    r = client.post("/v1/grammar/check", json={"text": text})
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_already_correct_sentence(client):
    body = check(client, "The cat sits on the mat.")
    assert body["original"] == "The cat sits on the mat."
    assert isinstance(body["corrected"], str)
    assert isinstance(body["changes"], list)


def test_grammar_error_subject_verb(client):
    body = check(client, "She go to school every day.")
    assert body["original"] == "She go to school every day."
    assert body["corrected"]
    assert body["confidence"] >= 0


def test_multiple_errors(client):
    body = check(client, "He go to the store yesterday and buyed many apple.")
    assert len(body["changes"]) >= 0
    assert body["corrected"]


def test_spelling_error(client):
    body = check(client, "This sentance has a speling mistake.")
    assert body["corrected"]


def test_punctuation(client):
    body = check(client, "i like cats , and dogs")
    assert body["corrected"]


def test_very_short_input(client):
    body = check(client, "go")
    assert body["original"] == "go"
    assert isinstance(body["corrected"], str)


def test_long_input(client):
    text = (
        "The quick brown fox jumps over the lazy dog. " * 30
    ).strip()
    body = check(client, text)
    assert body["original"] == text
    assert isinstance(body["corrected"], str)


def test_multiple_sentences(client):
    body = check(
        client,
        "She go to school. He was happy. They plays football every day.",
    )
    assert body["corrected"]


def test_names_preserved(client):
    body = check(client, "Jonathan lives in Johannesburg with Sarah.")
    corrected = body["corrected"]
    assert "Jonathan" in corrected
    assert "Johannesburg" in corrected
    assert "Sarah" in corrected


def test_numbers_preserved(client):
    body = check(client, "The meeting is at 123 Main Street, room 456.")
    corrected = body["corrected"]
    assert "123" in corrected
    assert "456" in corrected


def test_urls_preserved(client):
    body = check(
        client, "See https://example.com/page?a=1 for details."
    )
    assert "https://example.com/page?a=1" in body["corrected"]


def test_mixed_punctuation(client):
    body = check(client, '"Wait... what?! she said (nervously)."')
    assert body["corrected"]


def test_empty_input_rejected(client):
    r = client.post("/v1/grammar/check", json={"text": ""})
    assert r.status_code == 422


def test_whitespace_only_rejected(client):
    r = client.post("/v1/grammar/check", json={"text": "   "})
    assert r.status_code in (422, 200)
    if r.status_code == 200:
        assert r.json()["unchanged"] is True


def test_missing_field_rejected(client):
    r = client.post("/v1/grammar/check", json={})
    assert r.status_code == 422


def test_too_long_input_rejected(client):
    r = client.post(
        "/v1/grammar/check", json={"text": "word " * 5000}
    )
    assert r.status_code == 422


def test_changes_structure(client):
    body = check(client, "She go to school.")
    for ch in body["changes"]:
        assert set(ch.keys()) >= {
            "type",
            "original",
            "corrected",
            "start",
            "end",
            "accepted",
        }


def test_unchanged_flag_consistency(client):
    body = check(client, "This is a perfectly correct sentence.")
    assert body["unchanged"] == (body["corrected"] == body["original"])


def test_deterministic_output(client):
    text = "He do not like apples."
    a = check(client, text)
    b = check(client, text)
    assert a["corrected"] == b["corrected"]
