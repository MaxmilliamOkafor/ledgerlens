"""Environment-driven configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    seed: int = int(os.getenv("LEDGERLENS_SEED", "42"))
    n_samples: int = int(os.getenv("LEDGERLENS_N", "12000"))
    model_path: str = os.getenv("LEDGERLENS_MODEL", "models/model.joblib")
    model_card_url: str = os.getenv(
        "LEDGERLENS_MODEL_CARD",
        "https://github.com/MaxmilliamOkafor/ledgerlens/blob/main/MODEL_CARD.md",
    )


def get_settings() -> Settings:
    return Settings()
