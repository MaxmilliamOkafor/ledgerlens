"""Synthetic credit-default dataset modelled on the UCI "Default of Credit Card
Clients" schema (Yeh & Lien, 2009).

Why synthetic: the original dataset is hosted on OpenML/UCI, which is not always
reachable from CI or a hosted demo. This generator reproduces the *schema* and
realistic relationships deterministically, so the entire pipeline runs anywhere.

Limitations (see MODEL_CARD.md): the data is simulated. The default process is
driven by financially plausible features (repayment delinquency, credit
utilisation), and a protected attribute (``SEX``) is correlated with credit
limit as a *proxy* — this intentionally induces a measurable group disparity so
the fairness audit and mitigation have something real to act on. Numbers here
must not be read as statements about any real population.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "BILL_AMT1",
    "PAY_AMT1",
    "UTILISATION",
]
PROTECTED = "SEX"  # 1 = group A, 2 = group B


def generate(n: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    sex = rng.integers(1, 3, size=n)  # 1 or 2
    age = rng.integers(21, 70, size=n)
    education = rng.integers(1, 5, size=n)
    marriage = rng.integers(1, 4, size=n)

    # SEX correlates with credit limit (a realistic proxy / source of bias).
    base_limit = rng.normal(140_000, 60_000, size=n)
    limit = np.clip(base_limit + (sex == 1) * 25_000, 20_000, 500_000)

    # Repayment status: -1 paid duly ... higher = months delinquent.
    delinquency = rng.poisson(0.6, size=n) - 1
    pay_0 = np.clip(delinquency + rng.integers(-1, 2, size=n), -2, 8)
    pay_2 = np.clip(pay_0 + rng.integers(-1, 2, size=n), -2, 8)
    pay_3 = np.clip(pay_2 + rng.integers(-1, 2, size=n), -2, 8)

    bill = np.clip(rng.normal(0.4, 0.25, size=n) * limit, 0, None)
    utilisation = np.clip(bill / limit, 0, 2.0)
    pay_amt1 = np.clip(bill * rng.uniform(0.0, 0.3, size=n), 0, None)

    # Default probability driven by legitimate financial signals.
    logit = (
        -3.0
        + 0.95 * np.maximum(pay_0, 0)
        + 0.55 * np.maximum(pay_2, 0)
        + 0.35 * np.maximum(pay_3, 0)
        + 2.6 * utilisation
        - 0.000004 * limit
        - 0.02 * (age - 40)
    )
    p = 1 / (1 + np.exp(-logit))
    default = (rng.uniform(size=n) < p).astype(int)

    df = pd.DataFrame(
        {
            "LIMIT_BAL": limit.round(0),
            "AGE": age,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "BILL_AMT1": bill.round(0),
            "PAY_AMT1": pay_amt1.round(0),
            "UTILISATION": utilisation.round(4),
            "default": default,
        }
    )
    return df
