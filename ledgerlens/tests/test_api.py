"""API contract tests."""

from fastapi.testclient import TestClient

from ledgerlens.api import app

client = TestClient(app)

APPLICANT = {
    "LIMIT_BAL": 50000,
    "AGE": 35,
    "SEX": 1,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": 1,
    "BILL_AMT1": 40000,
    "PAY_AMT1": 1000,
    "UTILISATION": 0.8,
}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_score_contract():
    r = client.post("/score", json=APPLICANT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert body["decision"] in {"approve", "review", "decline"}
    assert len(body["top_drivers"]) == 5
    assert body["model_card"].startswith("http")


def test_higher_delinquency_raises_risk():
    low = dict(APPLICANT, PAY_0=-1, PAY_2=-1, PAY_3=-1, UTILISATION=0.1)
    high = dict(APPLICANT, PAY_0=6, PAY_2=6, PAY_3=6, UTILISATION=1.2)
    p_low = client.post("/score", json=low).json()["probability_of_default"]
    p_high = client.post("/score", json=high).json()["probability_of_default"]
    assert p_high > p_low


def test_validation_rejects_bad_input():
    bad = dict(APPLICANT, SEX=9)
    assert client.post("/score", json=bad).status_code == 422
