"""SHAP explanation shape and direction tests."""

from ledgerlens.explain import Explainer
from ledgerlens.train import train

_M = train(seed=1, n=4000)
_EX = Explainer(_M.raw)


def test_explanation_shape():
    row = _M.X_test.iloc[[0]]
    drivers = _EX.explain(row, top_k=5)
    assert len(drivers) == 5
    assert all(d.direction in {"increases_risk", "decreases_risk"} for d in drivers)


def test_shap_matrix_dimensions():
    X = _M.X_test.iloc[:10]
    mat = _EX.shap_matrix(X)
    assert mat.shape == (10, X.shape[1])
