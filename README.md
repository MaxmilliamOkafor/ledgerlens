# 🏦 LedgerLens — Explainable Credit-Risk Scoring API

> A calibrated credit-default API that returns a SHAP explanation for **every** decision, ships a published Model Card, and passes a Fairlearn bias audit with a mitigation that cuts the equalized-odds gap ~79% — ML built the way a regulated industry needs it.

<p align="center">
  <a href="https://maxmilliamokafor.github.io/ledgerlens/"><b>🔴 LIVE DEMO</b></a>
  &nbsp;·&nbsp;
  <a href="#-results-measured">Results</a>
  &nbsp;·&nbsp;
  <a href="MODEL_CARD.md">Model Card</a>
  &nbsp;·&nbsp;
  <a href="#-architecture">Architecture</a>
</p>

<p align="center">
  <img src="https://github.com/MaxmilliamOkafor/ledgerlens/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/explainability-SHAP-purple" alt="SHAP">
  <img src="https://img.shields.io/badge/fairness-Fairlearn-teal" alt="Fairlearn">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

<p align="center">
  <a href="https://maxmilliamokafor.github.io/ledgerlens/">
    <img src="docs/preview.svg" alt="LedgerLens what-if simulator preview — click to open" width="760">
  </a>
  <br>
  <em><a href="https://maxmilliamokafor.github.io/ledgerlens/">▶ Open the live demo</a> — drag the sliders and watch the score &amp; reasons update.</em>
</p>

---

## What it does

LedgerLens scores an applicant's probability of default and, for **every
request**, returns:

1. a **calibrated** PD (isotonic-calibrated XGBoost),
2. a per-decision **SHAP** explanation of the top risk drivers,
3. a link to a published **Model Card**, and
4. a decision band (`approve` / `review` / `decline`).

It ships a **Fairlearn bias audit** across a protected group with disparity
metrics and a mitigation, plus an interactive **what-if simulator**: move an
applicant's inputs and watch the score *and* the reasons update live.

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "LIMIT_BAL": 50000, "AGE": 35, "SEX": 1, "PAY_0": 2, "PAY_2": 2,
  "BILL_AMT1": 40000, "UTILISATION": 0.8 }'
# -> {"probability_of_default": 0.80, "decision": "decline",
#     "top_drivers": [{"feature": "PAY_0", "shap_value": 1.27, "direction": "increases_risk"}, ...],
#     "model_card": "https://.../MODEL_CARD.md"}
```

## 📊 Results (measured)

Held-out test set, n = 3,000 (reproduce: `python -m ledgerlens.train`):

| Metric | Value |
| --- | --- |
| ROC AUC | **0.813** |
| KS statistic | **0.468** |
| Brier score (calibration) | **0.102** |
| Scoring latency (model + SHAP) | ~3 ms/request |

### Fairness audit (`SEX`, before → after mitigation)

| Disparity metric | Before | After | Change |
| --- | --- | --- | --- |
| Equalized-odds difference | 0.0262 | **0.0056** | **−78.6%** |
| Demographic-parity difference | 0.0086 | **0.0001** | −99% |
| Overall accuracy | 0.8677 | 0.8680 | ≈ flat |

The `ThresholdOptimizer` (equalized-odds) mitigation nearly equalises the groups
**without sacrificing accuracy**. Full breakdown in [`MODEL_CARD.md`](MODEL_CARD.md).

> Data is **synthetic**, modelled on the UCI *Default of Credit Card Clients*
> schema (Yeh & Lien, 2009) so the pipeline runs anywhere; see the Model Card for
> the generative process and its limitations. Not for real lending decisions.

## 🏗 Architecture

```mermaid
flowchart LR
    DATA[data.py\nsynthetic credit data] --> TRAIN[train.py\nXGBoost + isotonic calibration]
    TRAIN --> MODEL[(calibrated model)]
    REQ[POST /score] --> API[api.py FastAPI]
    MODEL --> API
    API --> SHAP[explain.py\nTreeSHAP per request]
    SHAP --> API
    API --> RESP[PD + drivers + model-card link]
    MODEL --> FAIR[fairness.py\nFairlearn audit + ThresholdOptimizer]
    FAIR --> CARD[MODEL_CARD.md]
    MODEL --> SIM[Streamlit what-if simulator]
```

## 🚀 Quickstart

```bash
docker compose up                 # API (8000) + simulator (8501)
# API docs (Swagger) -> http://localhost:8000/docs

# or locally
pip install -r requirements-dev.txt
python -m ledgerlens.train                   # train + print metrics
uvicorn ledgerlens.api:app --reload          # scoring API + /docs
streamlit run app/streamlit_app.py           # what-if simulator
pytest                                       # tests
```

## 🧠 Design decisions & trade-offs

- **Calibration is non-negotiable for credit.** A risk score is only useful if
  "0.2" means a true ~20% default rate, so PDs are isotonic-calibrated and the
  Brier score is reported — raw XGBoost margins would be miscalibrated.
- **TreeSHAP via XGBoost's native `pred_contribs`.** It's the same Lundberg
  TreeSHAP, but computed inside XGBoost — fast enough to explain *every* request
  in the API and free of the `shap`↔`xgboost` version-coupling that breaks the
  external loader on XGBoost 3.x.
- **Fairness audit *and* mitigation, not just a metric.** Anyone can print a
  disparity number; showing a `ThresholdOptimizer` cut it ~79% with flat accuracy
  is the regulated-industry signal. Trade-off: post-processing equalises measured
  groups only, not intersectional or unmodelled ones — stated in the Model Card.
- **Model Card as a first-class artifact.** Intended use, data lineage,
  limitations, and ethics travel *with* the model and are linked from every API
  response, matching how model governance works in practice.
- **Synthetic, reproducible data over an unreachable download.** A deterministic
  generator modelled on a real schema makes CI, the demo, and the audit
  reproducible; the honest cost is that absolute numbers describe simulated, not
  real, borrowers.

## 🧪 Tests & CI

`pytest` covers the API contract (incl. 422 validation and monotonic risk),
explanation shape, and the fairness audit + mitigation. GitHub Actions runs
ruff + black + pytest on every push.

## 🔗 Live demo (GitHub Pages)

A self-contained demo lives in [`docs/index.html`](docs/index.html) and is served
free via GitHub Pages at **https://maxmilliamokafor.github.io/ledgerlens/** — the link
to put on a CV. It runs entirely in the browser with no backend.

**Turn it on once (≈20 s):** open the repo's *Settings → Pages → Build and
deployment*, set **Source: Deploy from a branch**, choose branch **`main`** and
folder **`/docs`**, then click **Save**. GitHub publishes the page within a minute —
no workflow, no build step.

## 📜 License

MIT © 2026 Maxmilliam Okafor
