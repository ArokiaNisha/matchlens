from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class RegisterIn(BaseModel):
    email: str
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: str
    password: str


class ProfileIn(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)
    years_experience: float | None = Field(default=None, ge=0, le=50)
    education: list[dict] = Field(default_factory=list, max_length=10)
    experience: list[dict] = Field(default_factory=list, max_length=15)
    skills: list[str] = Field(default_factory=list, max_length=60)
    preferred_roles: list[str] = Field(default_factory=list, max_length=10)
    preferred_locations: list[str] = Field(default_factory=list, max_length=15)
    remote_ok: bool = True
    salary_min_lpa: float | None = Field(default=None, ge=0, le=500)
    salary_floor_hard: bool = False
    authorized_countries: list[str] = Field(default_factory=lambda: ["India"], max_length=10)


class ProfileOut(ProfileIn):
    version: int = 1


class MatchIn(BaseModel):
    top_k: int = Field(default=15, ge=5, le=20)
    ranking_config_id: uuid.UUID | None = None
    remote_only: bool = False


class FeedbackIn(BaseModel):
    label: Literal["relevant", "partial", "not_relevant"]
    reason: str | None = Field(default=None, max_length=500)


class RankingConfigIn(BaseModel):
    name: str = Field(min_length=3, max_length=60)
    weights: dict[str, float]
    params: dict | None = None  # defaults to the hybrid defaults


class EvalRunIn(BaseModel):
    dataset_id: uuid.UUID
    ranking_config_id: uuid.UUID
    judge: bool = False


class LabelIn(BaseModel):
    label: int = Field(ge=0, le=2)
