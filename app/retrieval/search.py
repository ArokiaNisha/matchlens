"""Candidate generation: vector search + keyword search over the filtered set, fused with RRF."""

from __future__ import annotations

import re
from collections import defaultdict

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Job, JobEmbedding
from app.retrieval.embedder import cosine
from app.skills.taxonomy import fts_token


def rrf_fuse(rankings: list[list], k: int = 60) -> list:
    """Reciprocal Rank Fusion. Uses ranks, not scores, so retrievers with different scales combine safely."""
    scores: dict = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], str(i)))


def vector_topn(db: Session, qvec: list[float], conds: list, model: str, n: int) -> list[tuple]:
    """Top-n (job_id, cosine) among jobs passing the hard filters."""
    if settings.vector_backend == "pgvector":
        dist = JobEmbedding.embedding.cosine_distance(qvec)
        stmt = (
            select(Job.id, (1 - dist).label("cos"))
            .join(JobEmbedding, JobEmbedding.job_id == Job.id)
            .where(JobEmbedding.model == model, *conds)
            .order_by(dist)
            .limit(n)
        )
        return [(r.id, float(r.cos)) for r in db.execute(stmt)]
    stmt = select(Job.id, JobEmbedding.embedding).join(JobEmbedding, JobEmbedding.job_id == Job.id).where(
        JobEmbedding.model == model, *conds
    )
    scored = [(jid, cosine(qvec, list(emb))) for jid, emb in db.execute(stmt)]
    return sorted(scored, key=lambda t: (-t[1], str(t[0])))[:n]


def vector_scores(db: Session, qvec: list[float], ids: list, model: str) -> dict:
    """Cosine for specific jobs (needed for candidates that came only from keyword search)."""
    if not ids:
        return {}
    if settings.vector_backend == "pgvector":
        dist = JobEmbedding.embedding.cosine_distance(qvec)
        stmt = select(JobEmbedding.job_id, (1 - dist)).where(JobEmbedding.model == model, JobEmbedding.job_id.in_(ids))
        return {jid: float(c) for jid, c in db.execute(stmt)}
    stmt = select(JobEmbedding.job_id, JobEmbedding.embedding).where(JobEmbedding.model == model, JobEmbedding.job_id.in_(ids))
    return {jid: cosine(qvec, list(emb)) for jid, emb in db.execute(stmt)}


def build_tsquery(skills: list[str], roles: list[str]) -> str:
    toks: list[str] = []
    for s in skills:
        t = fts_token(s)
        if t:
            toks.append(t)
    for r in roles:
        words = [w for w in re.findall(r"[a-z0-9]+", r.lower()) if len(w) > 2]
        if words:
            toks.append("(" + " & ".join(words) + ")")
    return " | ".join(dict.fromkeys(toks))


def keyword_topn(db: Session, skills: list[str], roles: list[str], conds: list, n: int) -> list[tuple]:
    """Postgres full-text search over title, skills and description. Returns (job_id, ts_rank_cd)."""
    q = build_tsquery(skills, roles)
    if not q:
        return []
    tsq = func.to_tsquery("english", q)
    stmt = (
        select(Job.id, func.ts_rank_cd(Job.tsv, tsq).label("r"))
        .where(Job.tsv.op("@@")(tsq), *conds)
        .order_by(func.ts_rank_cd(Job.tsv, tsq).desc(), Job.id)
        .limit(n)
    )
    return [(r.id, float(r.r)) for r in db.execute(stmt)]
