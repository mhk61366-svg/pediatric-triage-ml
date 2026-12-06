"""Pydantic request/response models for the triage API."""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, Field, field_validator

from src.config import MAX_AGE
from src.form_spec import validate_answers
from src.predict import get_predictor

DISCLAIMER = ("Decision-support tool only. This is not a medical diagnosis and "
              "must not replace clinical judgement.")

# One answer: yes/no, a scale number, one option value, or several option values.
Answer = Union[bool, int, str, list[str]]


class PredictRequest(BaseModel):
    """What the frontend sends to POST /predict."""
    age: int = Field(ge=0, le=MAX_AGE, description="Age in whole years (0 to 12)")
    sex: Literal["F", "M"]
    answers: dict[str, Answer] = Field(
        default_factory=dict,
        description="Question code -> answer. Unanswered questions are simply omitted.",
        examples=[{"E_194": True, "E_209": True}],
    )

    @field_validator("answers")
    @classmethod
    def check_answers(cls, value: dict) -> dict:
        """Reject unknown questions, invalid options and ungated follow-ups."""
        errors = validate_answers(value, get_predictor().spec)
        if errors:
            raise ValueError("; ".join(errors))
        return value


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictResponse(BaseModel):
    """What POST /predict returns."""
    risk_category: Literal["High", "Moderate", "Low"]
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    top_features: list[FeatureContribution]
    latency_ms: float
    model_version: str
    disclaimer: str = DISCLAIMER
