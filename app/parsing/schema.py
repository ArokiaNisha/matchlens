from __future__ import annotations

from pydantic import BaseModel, Field


class Education(BaseModel):
    institution: str | None = None
    degree: str | None = None
    field: str | None = None
    year: int | None = None


class Experience(BaseModel):
    company: str | None = None
    title: str | None = None
    start: str | None = None
    end: str | None = None
    summary: str | None = None


class ParsedResume(BaseModel):
    """LLM structured output. Every field is optional: missing data must stay null, never guessed."""

    full_name: str | None = None
    years_experience: float | None = Field(default=None, ge=0, le=50)
    skills: list[str] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    salary_min_lpa: float | None = Field(default=None, ge=0, le=500)
    remote_ok: bool | None = None


PARSED_FIELDS = [
    "full_name", "years_experience", "skills", "education", "experience",
    "preferred_roles", "preferred_locations", "salary_min_lpa", "remote_ok",
]
