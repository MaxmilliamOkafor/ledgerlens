"""Fairness audit + mitigation tests."""

from ledgerlens.fairness import audit_and_mitigate
from ledgerlens.train import train

_M = train(seed=2, n=6000)


def test_audit_reports_groups_and_diffs():
    rep = audit_and_mitigate(_M.calibrated, _M.X_test, _M.y_test, _M.sex_test)
    assert set(rep["before"]["by_group"].keys()) == {1, 2}
    assert "demographic_parity_diff" in rep["before"]
    assert "equalized_odds_diff" in rep["before"]


def test_mitigation_does_not_worsen_equalized_odds():
    rep = audit_and_mitigate(_M.calibrated, _M.X_test, _M.y_test, _M.sex_test)
    assert (
        rep["after"]["equalized_odds_diff"]
        <= rep["before"]["equalized_odds_diff"] + 1e-6
    )
    # accuracy should remain reasonable after mitigation
    assert rep["after"]["accuracy"] > 0.7
