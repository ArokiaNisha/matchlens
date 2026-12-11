"""Run a ranking config against a frozen labeled dataset and store metrics in Postgres."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import EvaluationMetric, EvaluationPair, EvaluationRun, RankingConfig
from app.evaluation import metrics as M
from app.evaluation.dataset import EVAL_NOW
from app.evaluation.judge import judge_explanation
from app.explanation.evidence import build_evidence_pack
from app.explanation.generator import generate_explanation
from app.llm.client import LLMClient
from app.ranking.types import CandidateView
from app.retrieval.embedder import Embedder
from app.services.llm_log import persist_calls
from app.services.match import config_model
from app.services.pipeline import rank_for_candidate

METRIC_NAMES = ["p@5", "p@10", "p@5_lenient", "p@10_lenient", "recall@10", "ndcg@10", "unlabeled@10"]
JUDGE_SAMPLE_PER_PERSONA = 3


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001 - not a git checkout (e.g. container)
        return None


def persona_metrics(ranked: list, labels: dict) -> dict[str, float]:
    out: dict[str, float] = {
        "p@5": M.precision_at_k(ranked, labels, 5),
        "p@10": M.precision_at_k(ranked, labels, 10),
        "p@5_lenient": M.precision_at_k(ranked, labels, 5, min_label=1),
        "p@10_lenient": M.precision_at_k(ranked, labels, 10, min_label=1),
        "unlabeled@10": float(M.unlabeled_at_k(ranked, labels, 10)),
    }
    for name, val in (("recall@10", M.recall_at_k(ranked, labels, 10)), ("ndcg@10", M.ndcg_at_k(ranked, labels, 10))):
        if val is not None:
            out[name] = val
    return out


def run_eval(db: Session, run: EvaluationRun, embedder: Embedder, llm: LLMClient | None = None, judge: bool = False) -> EvaluationRun:
    """Deterministic given (dataset, config, seed, embedder): same inputs always give the same metrics."""
    try:
        cfg = config_model(db.get(RankingConfig, run.ranking_config_id))
        pairs = db.scalars(
            select(EvaluationPair).where(EvaluationPair.dataset_id == run.dataset_id, EvaluationPair.label.is_not(None))
        ).all()
        personas: dict[str, dict] = {}
        for p in pairs:
            d = personas.setdefault(p.persona_key, {"split": p.split, "snapshot": p.candidate_snapshot, "labels": {}})
            d["labels"][p.job_id] = p.label

        per_persona: dict[str, dict[str, float]] = {}
        judge_rows: list[dict[str, float]] = []
        for key, d in sorted(personas.items()):
            cand = CandidateView.from_dict(d["snapshot"])
            qvec = embedder.embed_queries([cand.text()])[0]
            res = rank_for_candidate(db, cand, qvec, cfg, EVAL_NOW, embedder, top_k=20)
            per_persona[key] = persona_metrics([s.job.id for s in res.scored], d["labels"])
            if judge and llm is not None:
                for s in res.scored[:JUDGE_SAMPLE_PER_PERSONA]:
                    pack = build_evidence_pack(
                        cand_skills=cand.skills, cand_years=cand.years, preferred_roles=cand.preferred_roles,
                        job=s.job.as_dict(), matched=s.matched, missing=s.missing, fit=s.fit,
                    )
                    oc = generate_explanation(pack, llm, settings.llm_fast_model)
                    scores, call = judge_explanation(llm, pack, oc.explanation.model_dump())
                    persist_calls(db, [*oc.calls, call], None)
                    if scores:
                        judge_rows.append({
                            "judge_faithfulness": scores.faithfulness, "judge_specificity": scores.specificity,
                            "judge_usefulness": scores.usefulness, "template_rate": float(oc.source == "template"),
                            "grounding": oc.grounding_score,
                        })

        for key, m in per_persona.items():
            for name, v in m.items():
                db.add(EvaluationMetric(run_id=run.id, metric=name, scope=f"persona:{key}", value=v))
        groups: dict[str, list[str]] = defaultdict(list)
        for key, d in personas.items():
            groups["all"].append(key)
            groups[f"split:{d['split']}"].append(key)
        for scope, keys in groups.items():
            for name in METRIC_NAMES:
                vals = [per_persona[k][name] for k in keys if name in per_persona[k]]
                if not vals:
                    continue
                lo, hi = M.bootstrap_ci(vals, run.seed)
                db.add(EvaluationMetric(run_id=run.id, metric=name, scope=scope, value=sum(vals) / len(vals), ci_low=lo, ci_high=hi))
        for name in ("judge_faithfulness", "judge_specificity", "judge_usefulness", "template_rate", "grounding"):
            vals = [r[name] for r in judge_rows]
            if vals:
                db.add(EvaluationMetric(run_id=run.id, metric=name, scope="all", value=sum(vals) / len(vals)))
        run.status = "done"
    except Exception as e:  # noqa: BLE001 - record the failure on the run instead of losing it
        db.rollback()
        run = db.get(EvaluationRun, run.id)
        run.status, run.error = "failed", f"{type(e).__name__}: {e}"[:500]
    run.finished_at = datetime.now(UTC)
    db.commit()
    return run


def start_run(db: Session, dataset_id, config_id, seed: int = 13, judge: bool = False) -> EvaluationRun:
    run = EvaluationRun(dataset_id=dataset_id, ranking_config_id=config_id, git_sha=git_sha(), seed=seed,
                        judge_model=settings.llm_judge_model if judge else None, status="running")
    db.add(run)
    db.commit()
    return run


def run_metrics(db: Session, run_id) -> dict[tuple[str, str], EvaluationMetric]:
    rows = db.scalars(select(EvaluationMetric).where(EvaluationMetric.run_id == run_id)).all()
    return {(m.scope, m.metric): m for m in rows}


def compare_runs(db: Session, run_a: EvaluationRun, run_b: EvaluationRun, scope_prefix: str = "split:test") -> dict:
    """Paired bootstrap on per-persona differences (B - A) for personas in the given split."""
    ma, mb = run_metrics(db, run_a.id), run_metrics(db, run_b.id)
    result: dict = {}
    for name in METRIC_NAMES:
        if name == "unlabeled@10":
            continue
        split = scope_prefix.split(":")[1] if scope_prefix.startswith("split:") else None
        pa = {s.split(":", 1)[1]: m.value for (s, n), m in ma.items() if n == name and s.startswith("persona:")}
        pb = {s.split(":", 1)[1]: m.value for (s, n), m in mb.items() if n == name and s.startswith("persona:")}
        if split:
            keep = {p.persona_key for p in db.scalars(
                select(EvaluationPair).where(EvaluationPair.dataset_id == run_a.dataset_id, EvaluationPair.split == split)
            )}
            pa, pb = {k: v for k, v in pa.items() if k in keep}, {k: v for k, v in pb.items() if k in keep}
        d = M.paired_bootstrap_diff(pa, pb, run_a.seed)
        d["a"] = sum(pa.values()) / len(pa) if pa else None
        d["b"] = sum(pb.values()) / len(pb) if pb else None
        result[name] = d
    return result
