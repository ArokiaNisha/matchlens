from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Job, JobEmbedding, RankingConfig
from app.ranking.scorer import default_configs
from app.retrieval.embedder import Embedder
from app.skills.taxonomy import fts_token

DEFAULT_JOBS_PATH = Path("data/jobs.seed.jsonl")


def job_search_text(j: dict) -> str:
    skills = " ".join(fts_token(s) for s in [*j["required_skills"], *j["nice_skills"]])
    return f"{j['title']} {skills} {j['description']}"


def job_embedding_text(j: Job | dict) -> str:
    g = (lambda k: j[k]) if isinstance(j, dict) else (lambda k: getattr(j, k))
    return (
        f"{g('title')} at {g('company')}. Required skills: {', '.join(g('required_skills'))}. "
        f"Nice to have: {', '.join(g('nice_skills'))}. {g('description')}"
    )[:1500]


def ensure_default_configs(db: Session) -> None:
    existing = {c.name for c in db.scalars(select(RankingConfig))}
    for cfg in default_configs():
        if cfg.name not in existing:
            db.add(RankingConfig(name=cfg.name, version=cfg.version, weights=cfg.weights, params=cfg.params,
                                 is_default=cfg.name == "hybrid-v1"))
    db.commit()


def seed_jobs(db: Session, embedder: Embedder, path: Path = DEFAULT_JOBS_PATH, batch: int = 64) -> tuple[int, int]:
    """Idempotent: inserts missing jobs, embeds jobs lacking a current embedding. Returns (inserted, embedded)."""
    ensure_default_configs(db)
    existing = {j.source_id for j in db.scalars(select(Job))}
    inserted = 0
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if d["source_id"] in existing:
            continue
        d["posted_at"] = date.fromisoformat(d["posted_at"])
        db.add(Job(**d, search_text=job_search_text(d), is_synthetic=True))
        inserted += 1
    db.commit()

    have = {
        (jid, th) for jid, th in db.execute(select(JobEmbedding.job_id, JobEmbedding.text_hash).where(JobEmbedding.model == embedder.name))
    }
    todo = []
    for job in db.scalars(select(Job)):
        text = job_embedding_text(job)
        h = hashlib.sha256(text.encode()).hexdigest()
        if (job.id, h) not in have:
            todo.append((job.id, text, h))
    embedded = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        vecs = embedder.embed_documents([t for _, t, _ in chunk])
        for (jid, _, h), v in zip(chunk, vecs):
            row = db.get(JobEmbedding, (jid, embedder.name))
            if row:
                row.embedding, row.text_hash = v, h
            else:
                db.add(JobEmbedding(job_id=jid, model=embedder.name, embedding=v, text_hash=h))
            embedded += 1
        db.commit()
    return inserted, embedded
