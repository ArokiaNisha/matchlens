"""Build a pooled evaluation dataset and (optionally) bootstrap it with SILVER labels.

Silver labels come from the generator's hidden ground truth (job role family) and are NOT human
judgement. They exist so the pipeline runs end to end before real labeling. Replace them with human
labels via the admin labeling page; the dashboard shows the labeler mix so this cannot be hidden.
"""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import EvaluationDataset, EvaluationPair, Job, RankingConfig
from app.ranking import features as F
from app.ranking.types import CandidateView
from app.retrieval.embedder import Embedder
from app.services.match import config_model
from app.services.pipeline import rank_for_candidate

EVAL_NOW = date(2026, 12, 1)  # fixed so recency features, and therefore results, are reproducible
POOL_K = 10
N_RANDOM = 3

ADJACENT = [
    {"backend", "fullstack"}, {"data_scientist", "ml_engineer"}, {"ml_engineer", "ai_llm_engineer"},
    {"data_scientist", "data_analyst"}, {"data_engineer", "backend"}, {"frontend", "fullstack"},
    {"devops", "backend"}, {"android", "cross_platform"}, {"data_scientist", "ai_llm_engineer"},
    {"data_analyst", "data_engineer"},
]


def load_personas(path: str | Path = "data/eval/personas.json") -> list[dict]:
    return json.loads(Path(path).read_text())


def silver_label(persona: dict, job: Job) -> int:
    cand = CandidateView.from_dict(persona["snapshot"])
    fam, target = job.meta.get("role_family"), persona["target_family"]
    cov = F.required_coverage(cand.skills, list(job.required_skills))
    sen = F.seniority_fit(cand.years, job.min_years, job.max_years)
    strong = cov >= 0.5 and sen >= 0.7
    if fam == target:
        label = 2 if strong else 1 if (cov >= 0.25 or sen >= 0.7) else 0
    elif {fam, target} in ADJACENT:
        label = 1 if strong else 0
    else:
        label = 0
    if F.location_fit(job.city, job.remote_type, cand.preferred_locations, cand.remote_ok) == 0.0:
        label = min(label, 1)
    return label


def build_dataset(
    db: Session, embedder: Embedder, name: str = "matchlens-eval", version: int = 1,
    personas: list[dict] | None = None, seed: int = 13,
) -> EvaluationDataset:
    """Pool = top-10 of baseline A + top-10 of hybrid B + 3 random jobs, shuffled (source hidden from labeler)."""
    personas = personas or load_personas()
    ds = EvaluationDataset(name=name, version=version, split_config={"seed": seed, "pool_k": POOL_K, "n_random": N_RANDOM})
    db.add(ds)
    db.flush()
    cfgs = {c.name: config_model(c) for c in db.scalars(select(RankingConfig))}
    rng = random.Random(seed)
    all_ids = list(db.scalars(select(Job.id).order_by(Job.source_id)))
    for p in personas:
        cand = CandidateView.from_dict(p["snapshot"])
        qvec = embedder.embed_queries([cand.text()])[0]
        pool: list = []
        for cname in ("baseline-skill-v1", "hybrid-v1"):
            res = rank_for_candidate(db, cand, qvec, cfgs[cname], EVAL_NOW, embedder, top_k=POOL_K)
            pool += [s.job.id for s in res.scored]
        pool = list(dict.fromkeys(pool))
        randoms = [j for j in rng.sample(all_ids, N_RANDOM + 10) if j not in pool][:N_RANDOM]
        pool += randoms
        rng.shuffle(pool)
        for jid in pool:
            db.add(EvaluationPair(dataset_id=ds.id, persona_key=p["key"], split=p["split"],
                                  candidate_snapshot={**p["snapshot"], "_target_family": p["target_family"]}, job_id=jid))
    db.commit()
    return ds


def apply_silver_labels(db: Session, dataset_id) -> int:
    pairs = db.scalars(select(EvaluationPair).where(EvaluationPair.dataset_id == dataset_id, EvaluationPair.label.is_(None))).all()
    n = 0
    for pair in pairs:
        job = db.get(Job, pair.job_id)
        persona = {"snapshot": pair.candidate_snapshot, "target_family": pair.candidate_snapshot.get("_target_family")}
        pair.label, pair.labeler = silver_label(persona, job), "silver-heuristic"
        n += 1
    db.commit()
    return n
