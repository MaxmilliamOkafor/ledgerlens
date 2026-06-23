"""Train a calibrated XGBoost credit-default model and report key metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from .data import FEATURES, generate


@dataclass
class TrainedModel:
    calibrated: CalibratedClassifierCV
    raw: XGBClassifier
    metrics: dict
    X_test: pd.DataFrame
    y_test: pd.Series
    sex_test: pd.Series


def ks_statistic(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between good/bad score distributions."""
    order = np.argsort(scores)
    y = np.asarray(y_true)[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def _new_xgb(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
    )


def train(seed: int = 42, n: int = 12000) -> TrainedModel:
    df = generate(n=n, seed=seed)
    X, y = df[FEATURES], df["default"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    # Raw model (kept for fast SHAP TreeExplainer) trained on all training data.
    raw = _new_xgb(seed)
    raw.fit(X_tr, y_tr)

    # Calibrated probabilities via isotonic regression with internal CV.
    calibrated = CalibratedClassifierCV(_new_xgb(seed), method="isotonic", cv=3)
    calibrated.fit(X_tr, y_tr)

    p_test = calibrated.predict_proba(X_te)[:, 1]
    metrics = {
        "auc": round(float(roc_auc_score(y_te, p_test)), 4),
        "ks": round(ks_statistic(y_te.to_numpy(), p_test), 4),
        "brier": round(float(brier_score_loss(y_te, p_test)), 4),
        "default_rate": round(float(y.mean()), 4),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    return TrainedModel(
        calibrated=calibrated,
        raw=raw,
        metrics=metrics,
        X_test=X_te,
        y_test=y_te,
        sex_test=X_te["SEX"],
    )


def save(model: TrainedModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "calibrated": model.calibrated,
            "raw": model.raw,
            "features": FEATURES,
            "metrics": model.metrics,
        },
        path,
    )


if __name__ == "__main__":
    import json

    m = train()
    print(json.dumps(m.metrics, indent=2))
