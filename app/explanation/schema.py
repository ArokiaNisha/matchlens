from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(min_length=3, max_length=200)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)


class ExplanationModel(BaseModel):
    """Structured output the LLM must return. Validated, then verified against the evidence pack."""

    summary: str = Field(min_length=10, max_length=280)
    strengths: list[Claim] = Field(min_length=1, max_length=4)
    gaps: list[Claim] = Field(default_factory=list, max_length=3)
    confidence: Literal["high", "medium", "low"] = "medium"
