"""Pydantic request/response schemas for the scoring API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Applicant(BaseModel):
    """One credit applicant. Fields mirror the UCI credit-default schema."""

    LIMIT_BAL: float = Field(..., ge=0, description="Credit limit.")
    AGE: int = Field(..., ge=18, le=100)
    SEX: int = Field(..., ge=1, le=2, description="Protected attribute (1 or 2).")
    EDUCATION: int = Field(1, ge=1, le=4)
    MARRIAGE: int = Field(1, ge=1, le=3)
    PAY_0: int = Field(0, ge=-2, le=8, description="Most-recent repayment status.")
    PAY_2: int = Field(0, ge=-2, le=8)
    PAY_3: int = Field(0, ge=-2, le=8)
    BILL_AMT1: float = Field(0, ge=0)
    PAY_AMT1: float = Field(0, ge=0)
    UTILISATION: float = Field(0.0, ge=0, le=2, description="Bill / limit.")


class DriverOut(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class ScoreResponse(BaseModel):
    probability_of_default: float = Field(..., ge=0, le=1)
    decision: str = Field(..., description="approve | review | decline")
    top_drivers: list[DriverOut]
    model_card: str
    model_version: str
