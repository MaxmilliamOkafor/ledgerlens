"""Fairness audit and mitigation across a protected group (SEX), via Fairlearn.

Reports selection rate, true/false positive rate per group, and the
demographic-parity and equalized-odds disparities. Then applies a
post-processing mitigation (ThresholdOptimizer) and re-measures, so the README
and MODEL_CARD can show the disparity *before and after*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import accuracy_score


@dataclass
class FairnessReport:
    by_group: dict
    demographic_parity_diff: float
    equalized_odds_diff: float
    accuracy: float


def _audit(y_true, y_pred, sensitive) -> FairnessReport:
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )
    return FairnessReport(
        by_group={
            k: {m: round(float(v), 4) for m, v in row.items()}
            for k, row in mf.by_group.to_dict("index").items()
        },
        demographic_parity_diff=round(
            float(
                demographic_parity_difference(
                    y_true, y_pred, sensitive_features=sensitive
                )
            ),
            4,
        ),
        equalized_odds_diff=round(
            float(
                equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
            ),
            4,
        ),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
    )


def audit_and_mitigate(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    sensitive: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Return before/after fairness reports around a ThresholdOptimizer mitigation."""
    proba = estimator.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    before = _audit(y, y_pred, sensitive)

    mitigator = ThresholdOptimizer(
        estimator=estimator,
        constraints="equalized_odds",
        predict_method="predict_proba",
        prefit=True,
    )
    mitigator.fit(X, y, sensitive_features=sensitive)
    y_pred_mit = mitigator.predict(X, sensitive_features=sensitive, random_state=0)
    after = _audit(y, np.asarray(y_pred_mit), sensitive)

    return {
        "before": before.__dict__,
        "after": after.__dict__,
        "eo_diff_reduction_pct": round(
            100
            * (before.equalized_odds_diff - after.equalized_odds_diff)
            / max(before.equalized_odds_diff, 1e-9),
            1,
        ),
    }
