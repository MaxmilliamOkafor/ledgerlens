"""Per-decision SHAP explanations for the credit-risk model.

Uses XGBoost's native TreeSHAP (``pred_contribs=True``) rather than the external
SHAP loader. This is the identical Lundberg TreeSHAP algorithm but computed by
XGBoost itself, which avoids version-coupling fragility between the ``shap`` and
``xgboost`` releases and is fast enough to run per-request in the API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from .data import FEATURES


@dataclass
class Driver:
    feature: str
    value: float
    shap_value: float
    direction: str  # "increases_risk" | "decreases_risk"


class Explainer:
    """TreeSHAP explanations over the raw XGBoost model."""

    def __init__(self, raw_model) -> None:
        self._booster = raw_model.get_booster()

    def shap_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Return SHAP contributions [n, n_features] (bias column dropped)."""
        dmat = xgb.DMatrix(X[FEATURES], feature_names=FEATURES)
        contribs = self._booster.predict(dmat, pred_contribs=True)
        return np.asarray(contribs)[:, :-1]  # drop bias term

    def explain(self, row: pd.DataFrame, top_k: int = 5) -> list[Driver]:
        """Return the top-k risk drivers for a single applicant row."""
        vals = self.shap_matrix(row)[0]
        idx = np.argsort(np.abs(vals))[::-1][:top_k]
        drivers = []
        for i in idx:
            feat = FEATURES[i]
            drivers.append(
                Driver(
                    feature=feat,
                    value=float(row[feat].iloc[0]),
                    shap_value=round(float(vals[i]), 4),
                    direction="increases_risk" if vals[i] > 0 else "decreases_risk",
                )
            )
        return drivers
