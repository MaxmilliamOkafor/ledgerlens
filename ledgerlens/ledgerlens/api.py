"""FastAPI scoring service: calibrated PD + per-decision SHAP + model card link."""

from __future__ import annotations

import pandas as pd
from fastapi import FastAPI

from . import __version__
from .config import get_settings
from .data import FEATURES
from .explain import Explainer
from .schemas import Applicant, DriverOut, ScoreResponse
from .train import train

app = FastAPI(
    title="LedgerLens — Explainable Credit-Risk API",
    version=__version__,
    description="Calibrated probability of default with a SHAP explanation for "
    "every decision and a published Model Card.",
)
_STATE: dict = {}


def _ensure_model() -> None:
    if _STATE:
        return
    s = get_settings()
    model = train(seed=s.seed, n=s.n_samples)
    _STATE["model"] = model
    _STATE["explainer"] = Explainer(model.raw)
    _STATE["card"] = s.model_card_url


def _decision(pd_prob: float) -> str:
    if pd_prob < 0.15:
        return "approve"
    if pd_prob < 0.45:
        return "review"
    return "decline"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/metrics")
def metrics() -> dict:
    _ensure_model()
    return _STATE["model"].metrics


@app.post("/score", response_model=ScoreResponse)
def score(applicant: Applicant) -> ScoreResponse:
    _ensure_model()
    row = pd.DataFrame([applicant.model_dump()])[FEATURES]
    prob = float(_STATE["model"].calibrated.predict_proba(row)[:, 1][0])
    drivers = [
        DriverOut(**d.__dict__) for d in _STATE["explainer"].explain(row, top_k=5)
    ]
    return ScoreResponse(
        probability_of_default=round(prob, 4),
        decision=_decision(prob),
        top_drivers=drivers,
        model_card=_STATE["card"],
        model_version=__version__,
    )
