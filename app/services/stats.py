"""Dashboard aggregates computed in SQL (percentiles via percentile_cont)."""

from __future__ import annotations

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import (
    EvaluationPair,
    LLMCall,
    Recommendation,
    RecommendationFeedback,
)


def overview(db: Session) -> dict:
    lat = db.execute(text("""
        SELECT count(*) AS n,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY total_ms)    AS total_p50,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms)    AS total_p95,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY retrieve_ms + rank_ms) AS retrieve_rank_p95,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY explain_ms)  AS explain_p50,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY explain_ms)  AS explain_p95
        FROM match_requests WHERE status = 'ok'
    """)).mappings().one()
    n_requests = lat["n"] or 0
    n_recs = db.scalar(select(func.count()).select_from(Recommendation)) or 0
    cost = db.scalar(select(func.coalesce(func.sum(LLMCall.cost_usd), 0.0))) or 0.0
    cost_by_purpose = {p: float(c) for p, c in db.execute(select(LLMCall.purpose, func.sum(LLMCall.cost_usd)).group_by(LLMCall.purpose))}

    fb = dict(db.execute(select(RecommendationFeedback.label, func.count()).where(RecommendationFeedback.label.is_not(None)).group_by(RecommendationFeedback.label)).all())
    fb_total = sum(fb.values())
    sources = dict(db.execute(select(Recommendation.explanation_source, func.count()).group_by(Recommendation.explanation_source)).all())
    judge = db.execute(text("""
        SELECT avg((judge_scores->>'faithfulness')::float) AS f, avg((judge_scores->>'specificity')::float) AS s,
               avg((judge_scores->>'usefulness')::float) AS u, count(*) AS n
        FROM recommendations WHERE judge_scores IS NOT NULL
    """)).mappings().one()
    llm_status = dict(db.execute(select(LLMCall.status, func.count()).where(LLMCall.purpose == "explain").group_by(LLMCall.status)).all())
    labelers = dict(db.execute(select(EvaluationPair.labeler, func.count()).where(EvaluationPair.label.is_not(None)).group_by(EvaluationPair.labeler)).all())
    users_with_feedback = db.scalar(select(func.count(func.distinct(RecommendationFeedback.user_id))).where(RecommendationFeedback.label.is_not(None))) or 0

    def r(x):
        return None if x is None else round(float(x), 1)

    return {
        "match_requests": n_requests,
        "recommendations": n_recs,
        "latency_ms": {k: r(lat[k]) for k in ("total_p50", "total_p95", "retrieve_rank_p95", "explain_p50", "explain_p95")},
        "cost": {
            "total_usd": round(float(cost), 5),
            "per_request_usd": round(float(cost) / n_requests, 6) if n_requests else None,
            "per_recommendation_usd": round(float(cost) / n_recs, 6) if n_recs else None,
            "per_request_inr": round(float(cost) / n_requests * settings.usd_inr, 4) if n_requests else None,
            "by_purpose_usd": cost_by_purpose,
        },
        "feedback": {
            "total": fb_total, "by_label": fb, "users": users_with_feedback,
            "relevant_rate": round(fb.get("relevant", 0) / fb_total, 3) if fb_total else None,
            "lenient_rate": round((fb.get("relevant", 0) + fb.get("partial", 0)) / fb_total, 3) if fb_total else None,
        },
        "explanations": {
            "by_source": sources,
            "template_rate": round(sources.get("template", 0) / sum(sources.values()), 3) if sources else None,
            "llm_call_status": llm_status,
            "judge": {"faithfulness": r(judge["f"]), "specificity": r(judge["s"]), "usefulness": r(judge["u"]), "n": judge["n"]},
        },
        "eval_labelers": labelers,
    }
