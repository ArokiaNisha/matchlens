"""Retrieve -> rank, shared by the live match flow and the evaluation runner (so they cannot drift)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Job
from app.ranking.scorer import ScoredJob, score_jobs
from app.ranking.types import CandidateView, JobView, RankingConfigModel
from app.retrieval.embedder import Embedder, cosine
from app.retrieval.filters import build_conditions, relaxation_levels
from app.retrieval.search import keyword_topn, rrf_fuse, vector_scores, vector_topn


@dataclass
class PipelineResult:
    scored: list[ScoredJob]
    relaxed: list[str] = field(default_factory=list)
    candidate_count: int = 0
    retrieve_ms: int = 0
    rank_ms: int = 0


def job_to_view(j: Job) -> JobView:
    return JobView(
        id=j.id, title=j.title, company=j.company, city=j.city, country=j.country, remote_type=j.remote_type,
        required=list(j.required_skills), nice=list(j.nice_skills), min_years=j.min_years, max_years=j.max_years,
        salary_min=j.salary_min_lpa, salary_max=j.salary_max_lpa, posted_at=j.posted_at, visa=j.visa_sponsorship,
        seniority=j.seniority, description=j.description,
    )


_TITLE_VECS: dict[tuple[str, str], list[float]] = {}


def _title_vec(embedder: Embedder, title: str) -> list[float]:
    key = (embedder.name, title)
    if key not in _TITLE_VECS:
        _TITLE_VECS[key] = embedder.embed_documents([title])[0]
    return _TITLE_VECS[key]


def _role_cosines(embedder: Embedder, roles: list[str], jobs: list[JobView]) -> dict:
    if not roles:
        return {}
    role_vecs = embedder.embed_queries(roles)
    return {j.id: max(cosine(rv, _title_vec(embedder, j.title)) for rv in role_vecs) for j in jobs}


def rank_for_candidate(
    db: Session,
    cand: CandidateView,
    qvec: list[float],
    cfg: RankingConfigModel,
    now: date,
    embedder: Embedder,
    top_k: int = 15,
    remote_only: bool = False,
) -> PipelineResult:
    p = cfg.params
    min_candidates = p["min_candidates"]
    pool = p["candidate_pool"]
    relaxed: list[str] = []
    scored: list[ScoredJob] = []
    retrieve_ms = rank_ms = 0

    levels = relaxation_levels()
    for i, relaxed in enumerate(levels):
        t0 = time.perf_counter()
        conds = build_conditions(cand, relaxed, remote_only, p["experience_slack_years"])
        if cfg.ranker == "baseline":
            ids = list(db.scalars(select(Job.id).where(*conds)))
            cos_sem: dict = {}
        else:
            vec_hits = vector_topn(db, qvec, conds, embedder.name, pool)
            kw_hits = keyword_topn(db, cand.skills, cand.preferred_roles, conds, pool)
            ids = rrf_fuse([[i for i, _ in vec_hits], [i for i, _ in kw_hits]], p["rrf_k"])[: pool * 2]
            cos_sem = dict(vec_hits)
            missing = [i for i in ids if i not in cos_sem]
            cos_sem.update(vector_scores(db, qvec, missing, embedder.name))
        jobs = [job_to_view(j) for j in db.scalars(select(Job).where(Job.id.in_(ids)))] if ids else []
        retrieve_ms += int((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        cos_role = _role_cosines(embedder, cand.preferred_roles, jobs) if cfg.ranker != "baseline" else {}
        # Dropping the "skills" filter also drops the required-coverage floor, otherwise relaxing would be a no-op.
        eff_cfg = cfg.model_copy(update={"params": {**p, "min_skill_fraction": 0.0}}) if "skills" in relaxed else cfg
        scored = score_jobs(cand, jobs, cos_sem, cos_role, eff_cfg, now, embedder.key)
        rank_ms += int((time.perf_counter() - t1) * 1000)
        if len(scored) >= min_candidates or i == len(levels) - 1:
            break

    return PipelineResult(scored[:top_k], list(relaxed), len(scored), retrieve_ms, rank_ms)
