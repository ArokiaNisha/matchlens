"""End-to-end match flow: retrieve -> rank -> explain (bounded) -> persist."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import CandidateProfile, Job, MatchRequest, RankingConfig, Recommendation
from app.errors import AppError
from app.explanation.evidence import build_evidence_pack, cache_key
from app.explanation.generator import CallRecord, ExplainOutcome, explain_from_cache, generate_explanation
from app.explanation.template import template_explanation
from app.llm.client import LLMClient, get_llm_client
from app.ranking.scorer import ScoredJob
from app.ranking.types import CandidateView, RankingConfigModel
from app.retrieval.embedder import Embedder, get_embedder
from app.services.llm_log import cached_responses, persist_calls
from app.services.pipeline import rank_for_candidate
from app.services.profile import ensure_embedding, is_complete, profile_view


def config_model(row: RankingConfig) -> RankingConfigModel:
    return RankingConfigModel(name=row.name, version=row.version, weights=row.weights, params=row.params)


def load_config(db: Session, config_id: uuid.UUID | None) -> RankingConfig:
    row = db.get(RankingConfig, config_id) if config_id else db.scalar(select(RankingConfig).where(RankingConfig.is_default))
    if row is None:
        raise AppError(404, "config_not_found", "Ranking config not found. Run the seed script first.")
    return row


def _pack_for(cand: CandidateView, s: ScoredJob) -> dict:
    return build_evidence_pack(
        cand_skills=cand.skills, cand_years=cand.years, preferred_roles=cand.preferred_roles,
        job=s.job.as_dict(), matched=s.matched, missing=s.missing, fit=s.fit,
    )


def explain_all(
    db: Session, cand: CandidateView, scored: list[ScoredJob], llm: LLMClient
) -> tuple[list[ExplainOutcome], list[CallRecord]]:
    """LLM explanations for the top N under a wall-clock budget; template for the rest or on any failure."""
    model = settings.llm_fast_model
    packs = [_pack_for(cand, s) for s in scored]
    n_llm = min(settings.explain_top_n, len(scored))
    keys = [cache_key(p, model) for p in packs[:n_llm]]
    cache = cached_responses(db, keys)

    outcomes: list[ExplainOutcome | None] = [None] * len(scored)
    pending: list[int] = []
    for i in range(n_llm):
        hit = explain_from_cache(packs[i], model, cache[keys[i]]) if keys[i] in cache else None
        if hit:
            outcomes[i] = hit
        else:
            pending.append(i)

    calls: list[CallRecord] = []
    if pending:
        pool = ThreadPoolExecutor(max_workers=settings.explain_concurrency)
        futs = {pool.submit(generate_explanation, packs[i], llm, model): i for i in pending}
        done, _ = wait(futs, timeout=settings.explain_budget_s)
        pool.shutdown(wait=False, cancel_futures=True)
        for fut, i in futs.items():
            if fut in done and not fut.exception():
                oc = fut.result()
                outcomes[i] = oc
                calls += oc.calls
            else:
                reason = "budget" if fut not in done else "crash"
                outcomes[i] = ExplainOutcome(template_explanation(packs[i]), "template", 1.0, fallback_reason=reason)

    for i, oc in enumerate(outcomes):
        if oc is None:
            outcomes[i] = ExplainOutcome(template_explanation(packs[i]), "template", 1.0)
    return outcomes, calls  # type: ignore[return-value]


def run_match(
    db: Session,
    profile: CandidateProfile,
    top_k: int = 15,
    config_id: uuid.UUID | None = None,
    remote_only: bool = False,
    request_id: str | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    now: date | None = None,
) -> MatchRequest:
    if not is_complete(profile):
        raise AppError(422, "profile_incomplete", "Add at least one skill to your profile before matching.")
    embedder = embedder or get_embedder()
    llm = llm or get_llm_client()
    cfg_row = load_config(db, config_id)
    cfg = config_model(cfg_row)
    t0 = time.perf_counter()

    qvec = ensure_embedding(db, profile, embedder)
    cand = profile_view(profile)
    res = rank_for_candidate(db, cand, qvec, cfg, now or date.today(), embedder, top_k, remote_only)

    t_exp = time.perf_counter()
    outcomes, calls = explain_all(db, cand, res.scored, llm) if res.scored else ([], [])
    explain_ms = int((time.perf_counter() - t_exp) * 1000)

    mr = MatchRequest(
        profile_id=profile.id, profile_version=profile.version, ranking_config_id=cfg_row.id,
        filters={"remote_only": remote_only, "top_k": top_k}, relaxed_filters=res.relaxed,
        candidate_count=res.candidate_count, retrieve_ms=res.retrieve_ms, rank_ms=res.rank_ms,
        explain_ms=explain_ms, total_ms=int((time.perf_counter() - t0) * 1000), request_id=request_id,
        status="ok" if res.scored else "empty",
    )
    db.add(mr)
    db.flush()
    for rank, (s, oc) in enumerate(zip(res.scored, outcomes), start=1):
        db.add(Recommendation(
            match_request_id=mr.id, job_id=s.job.id, rank=rank, score=s.score, features=s.features,
            matched_skills=s.matched, missing_skills=s.missing, fit=s.fit,
            explanation=oc.explanation.model_dump(), explanation_source=oc.source, grounding_score=oc.grounding_score,
        ))
    persist_calls(db, calls, request_id)
    db.commit()
    return mr


def serialize_match(db: Session, mr: MatchRequest) -> dict:
    cfg = db.get(RankingConfig, mr.ranking_config_id)
    recs = db.execute(
        select(Recommendation, Job).join(Job, Job.id == Recommendation.job_id)
        .where(Recommendation.match_request_id == mr.id).order_by(Recommendation.rank)
    ).all()
    return {
        "match_request_id": str(mr.id),
        "ranking_config": {"id": str(cfg.id), "name": cfg.name, "version": cfg.version},
        "relaxed_filters": mr.relaxed_filters or [],
        "candidate_count": mr.candidate_count,
        "status": mr.status,
        "timings_ms": {"retrieve": mr.retrieve_ms, "rank": mr.rank_ms, "explain": mr.explain_ms, "total": mr.total_ms},
        "recommendations": [
            {
                "id": str(r.id), "rank": r.rank, "score": r.score,
                "job": {
                    "id": str(j.id), "title": j.title, "company": j.company, "city": j.city, "country": j.country,
                    "remote_type": j.remote_type, "salary_min_lpa": j.salary_min_lpa, "salary_max_lpa": j.salary_max_lpa,
                    "min_years": j.min_years, "max_years": j.max_years, "required_skills": j.required_skills,
                },
                "features": r.features, "matched_skills": r.matched_skills, "missing_skills": r.missing_skills,
                "fit": r.fit,
                "explanation": {**r.explanation, "source": r.explanation_source, "grounding_score": r.grounding_score},
                "judge_scores": r.judge_scores,
            }
            for r, j in recs
        ],
    }
