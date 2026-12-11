from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel


@dataclass
class CandidateView:
    skills: list[str]
    years: float
    preferred_roles: list[str] = field(default_factory=list)
    preferred_locations: list[str] = field(default_factory=list)
    remote_ok: bool = True
    salary_min_lpa: float | None = None
    salary_floor_hard: bool = False
    authorized_countries: list[str] = field(default_factory=lambda: ["India"])
    education: list[dict] = field(default_factory=list)
    experience: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateView:
        return cls(
            skills=list(d.get("skills") or []),
            years=float(d.get("years_experience") or d.get("years") or 0),
            preferred_roles=list(d.get("preferred_roles") or []),
            preferred_locations=list(d.get("preferred_locations") or []),
            remote_ok=bool(d.get("remote_ok", True)),
            salary_min_lpa=d.get("salary_min_lpa"),
            salary_floor_hard=bool(d.get("salary_floor_hard", False)),
            authorized_countries=list(d.get("authorized_countries") or ["India"]),
            education=list(d.get("education") or []),
            experience=list(d.get("experience") or []),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "skills": self.skills, "years_experience": self.years, "preferred_roles": self.preferred_roles,
            "preferred_locations": self.preferred_locations, "remote_ok": self.remote_ok,
            "salary_min_lpa": self.salary_min_lpa, "salary_floor_hard": self.salary_floor_hard,
            "authorized_countries": self.authorized_countries, "education": self.education,
            "experience": self.experience,
        }

    def text(self) -> str:
        """Text that is embedded as the candidate's query vector."""
        parts = []
        if self.preferred_roles:
            parts.append("Looking for: " + ", ".join(self.preferred_roles))
        if self.skills:
            parts.append("Skills: " + ", ".join(self.skills))
        parts.append(f"Experience: {self.years:g} years")
        for e in self.experience[:3]:
            parts.append(" ".join(str(e.get(k) or "") for k in ("title", "company", "summary")).strip())
        for e in self.education[:2]:
            parts.append(" ".join(str(e.get(k) or "") for k in ("degree", "field", "institution")).strip())
        return ". ".join(p for p in parts if p)

    def text_hash(self) -> str:
        return hashlib.sha256(self.text().encode()).hexdigest()


@dataclass
class JobView:
    id: Any
    title: str
    company: str
    city: str
    country: str
    remote_type: str
    required: list[str]
    nice: list[str]
    min_years: float
    max_years: float
    salary_min: float | None
    salary_max: float | None
    posted_at: date
    visa: bool = False
    seniority: str = ""
    description: str = ""

    def as_dict(self) -> dict:
        return {
            "title": self.title, "company": self.company, "required_skills": self.required,
            "nice_skills": self.nice, "min_years": self.min_years, "max_years": self.max_years,
            "city": self.city, "remote_type": self.remote_type, "salary_min_lpa": self.salary_min,
            "salary_max_lpa": self.salary_max,
        }


class RankingConfigModel(BaseModel):
    name: str
    version: int = 1
    weights: dict[str, float]
    params: dict[str, Any]

    @property
    def ranker(self) -> str:
        return self.params.get("ranker", "hybrid")


Ranker = Literal["hybrid", "baseline"]
