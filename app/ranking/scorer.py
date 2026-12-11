"""Transparent weighted ranking. Every recommendation stores its per-feature breakdown."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from app.ranking import features as F
from app.ranking.types import CandidateView, JobView, RankingConfigModel

DEFAULT_WEIGHTS = {
    "semantic": 0.35, "skill": 0.30, "role": 0.10, "seniority": 0.10,
    "location": 0.05, "salary": 0.05, "recency": 0.05,
}
DEFAULT_PARAMS = {
    "ranker": "hybrid",
    # Calibration bounds map raw cosine to [0, 1]; they depend on the embedding model.
    "sem_bounds": {"fastembed": [0.45, 0.85], "hash": [0.05, 0.45]},
    "role_bounds": {"fastembed": [0.45, 0.85], "hash": [0.05, 0.45]},
    "half_life_days": 30,
    "min_skill_fraction": 0.25,
    "min_candidates": 15,
    "candidate_pool": 100,
    "rrf_k": 60,
    "experience_slack_years": 1.0,
}
BASELINE_PARAMS = {**DEFAULT_PARAMS, "ranker": "baseline", "min_skill_fraction": 0.0}


def default_configs() -> list[RankingConfigModel]:
    return [
        RankingConfigModel(name="baseline-skill-v1", version=1, weights={"skill": 1.0}, params=BASELINE_PARAMS),
        RankingConfigModel(name="hybrid-v1", version=1, weights=DEFAULT_WEIGHTS, params=DEFAULT_PARAMS),
    ]


@dataclass
class ScoredJob:
    job: JobView
    score: float  # 0-100
    features: dict[str, float]
    matched: list[str]
    missing: list[str]
    fit: dict[str, str]


def _fit_labels(cand: CandidateView, job: JobView, feats: dict[str, float]) -> dict[str, str]:
    return {
        "location": F.label_from_score(feats.get("location", F.location_fit(job.city, job.remote_type, cand.preferred_locations, cand.remote_ok))),
        "salary": F.label_from_score(
            F.salary_fit(job.salary_min, job.salary_max, cand.salary_min_lpa),
            known=cand.salary_min_lpa is not None and job.salary_max is not None,
        ),
        "role": F.label_from_score(feats.get("role", 0.0), known=bool(cand.preferred_roles) and "role" in feats),
        "seniority": F.label_from_score(F.seniority_fit(cand.years, job.min_years, job.max_years)),
    }


def score_jobs(
    cand: CandidateView,
    jobs: list[JobView],
    cos_sem: dict,
    cos_role: dict,
    cfg: RankingConfigModel,
    now: date,
    embedder_key: str = "hash",
) -> list[ScoredJob]:
    """Score and sort candidates. Ties break on recency, then id, so results are deterministic."""
    p = cfg.params
    w = cfg.weights
    s_lo, s_hi = p["sem_bounds"][embedder_key]
    r_lo, r_hi = p["role_bounds"][embedder_key]
    out: list[ScoredJob] = []
    for job in jobs:
        cov, matched, missing = F.skill_overlap(cand.skills, job.required, job.nice)
        if cfg.ranker != "baseline" and F.required_coverage(cand.skills, job.required) < p["min_skill_fraction"]:
            continue
        if cfg.ranker == "baseline":
            feats = {"skill": F.required_coverage(cand.skills, job.required)}
            score = 100 * feats["skill"]
        else:
            feats = {
                "semantic": F.calibrate(cos_sem.get(job.id, 0.0), s_lo, s_hi),
                "skill": cov,
                "role": F.calibrate(cos_role.get(job.id, 0.0), r_lo, r_hi) if cand.preferred_roles else 0.5,
                "seniority": F.seniority_fit(cand.years, job.min_years, job.max_years),
                "location": F.location_fit(job.city, job.remote_type, cand.preferred_locations, cand.remote_ok),
                "salary": F.salary_fit(job.salary_min, job.salary_max, cand.salary_min_lpa),
                "recency": F.recency(job.posted_at, now, p["half_life_days"]),
            }
            total_w = sum(w.values()) or 1.0
            score = 100 * sum(w.get(k, 0.0) * v for k, v in feats.items()) / total_w
        feats = {k: round(v, 4) for k, v in feats.items()}
        out.append(ScoredJob(job, round(score, 2), feats, matched, missing, _fit_labels(cand, job, feats)))
    out.sort(key=lambda s: (-s.score, -s.job.posted_at.toordinal(), str(s.job.id)))
    return out
