from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import LLMCall
from app.explanation.generator import CallRecord
from app.llm.prompts import PROMPT_VERSION


def persist_calls(db: Session, calls: list[CallRecord], request_id: str | None) -> list[LLMCall]:
    rows: list[LLMCall] = []
    for c in calls:
        row = LLMCall(
            purpose=c.purpose, model=c.model, prompt_version=PROMPT_VERSION, cache_key=c.cache_key,
            response_json=c.response_json, tokens_in=c.tokens_in, tokens_out=c.tokens_out,
            cost_usd=c.cost_usd, latency_ms=c.latency_ms, status=c.status, error=c.error, request_id=request_id,
        )
        try:
            with db.begin_nested():  # a duplicate cache key (race) must not abort the whole request
                db.add(row)
                db.flush()
        except IntegrityError:
            continue
        rows.append(row)
    return rows


def cached_responses(db: Session, keys: list[str]) -> dict[str, dict]:
    if not keys:
        return {}
    stmt = select(LLMCall.cache_key, LLMCall.response_json).where(LLMCall.cache_key.in_(keys), LLMCall.status == "ok")
    return {k: v for k, v in db.execute(stmt) if v}
