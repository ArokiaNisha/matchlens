"""LLM-as-judge for explanation quality. A different (larger) model than the generator; humans stay ground truth."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.explanation.generator import CallRecord
from app.llm.client import LLMClient, LLMError, cost_usd, parse_json_loose
from app.llm.prompts import JUDGE_SYSTEM


class JudgeScores(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    usefulness: int = Field(ge=1, le=5)
    comment: str = ""


def judge_explanation(llm: LLMClient, pack: dict, explanation: dict) -> tuple[JudgeScores | None, CallRecord]:
    model = settings.llm_judge_model
    user = json.dumps({"evidence_pack": pack, "explanation": explanation})
    try:
        res = llm.complete_json(system=JUDGE_SYSTEM, user=user, model=model, purpose="judge", max_tokens=300)
    except LLMError as e:
        return None, CallRecord("judge", model, e.kind if e.kind != "malformed" else "error", latency_ms=e.latency_ms, error=str(e)[:300])
    rec = CallRecord("judge", model, "ok", res.tokens_in, res.tokens_out, cost_usd(model, res.tokens_in, res.tokens_out), res.latency_ms)
    try:
        return JudgeScores.model_validate(parse_json_loose(res.text)), rec
    except (LLMError, ValidationError) as e:
        rec.status, rec.error = "invalid", str(e)[:300]
        return None, rec
