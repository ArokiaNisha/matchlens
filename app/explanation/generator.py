"""LLM explanation with structured output, verification, one retry, and a template fallback.

Deliberately database-free so it can run in worker threads; the caller persists `calls`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.explanation.evidence import cache_key
from app.explanation.schema import ExplanationModel
from app.explanation.template import template_explanation
from app.explanation.verifier import verify_explanation
from app.llm.client import LLMClient, LLMError, cost_usd, parse_json_loose
from app.llm.prompts import EXPLAIN_SYSTEM

log = logging.getLogger("matchlens.explain")


@dataclass
class CallRecord:
    purpose: str
    model: str
    status: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    error: str | None = None
    cache_key: str | None = None
    response_json: dict | None = None


@dataclass
class ExplainOutcome:
    explanation: ExplanationModel
    source: str  # llm | cache | template
    grounding_score: float
    calls: list[CallRecord] = field(default_factory=list)
    fallback_reason: str | None = None


def _user_prompt(pack: dict, violations: list[str] | None) -> str:
    payload: dict = {"evidence_pack": pack}
    if violations:
        payload["previous_attempt_errors"] = violations[:6]
    return json.dumps(payload)


def explain_from_cache(pack: dict, model: str, cached: dict) -> ExplainOutcome | None:
    """Re-verify a cached explanation; a stale or corrupt cache entry is treated as a miss."""
    try:
        expl = ExplanationModel.model_validate(cached)
    except ValidationError:
        return None
    result = verify_explanation(expl, pack)
    if not result.ok:
        return None
    return ExplainOutcome(expl, "cache", result.grounding_score)


def generate_explanation(pack: dict, llm: LLMClient, model: str) -> ExplainOutcome:
    calls: list[CallRecord] = []
    violations: list[str] | None = None
    reason = "unknown"
    key = cache_key(pack, model)

    for attempt in range(2):
        try:
            res = llm.complete_json(system=EXPLAIN_SYSTEM, user=_user_prompt(pack, violations), model=model, purpose="explain")
        except LLMError as e:
            calls.append(CallRecord("explain", model, e.kind if e.kind != "malformed" else "error",
                                    latency_ms=e.latency_ms, error=str(e)[:300]))
            reason = e.kind
            break  # timeouts / rate limits: do not burn the latency budget on a retry

        rec = CallRecord("explain", model, "ok", res.tokens_in, res.tokens_out,
                         cost_usd(model, res.tokens_in, res.tokens_out), res.latency_ms)
        calls.append(rec)
        try:
            expl = ExplanationModel.model_validate(parse_json_loose(res.text))
        except (LLMError, ValidationError) as e:
            rec.status, rec.error = "invalid", f"schema: {str(e)[:250]}"
            violations, reason = ["output was not valid JSON for the required schema"], "malformed"
            continue
        check = verify_explanation(expl, pack)
        if check.ok:
            rec.cache_key, rec.response_json = key, expl.model_dump()
            return ExplainOutcome(expl, "llm", check.grounding_score, calls)
        rec.status, rec.error = "invalid", "; ".join(check.violations)[:300]
        violations, reason = check.violations, "unverified"

    log.info("explanation fell back to template: %s", reason)
    return ExplainOutcome(template_explanation(pack), "template", 1.0, calls, fallback_reason=reason)
