"""LLM resume parsing with schema validation, grounding checks, and a heuristic fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.config import settings
from app.explanation.generator import CallRecord
from app.llm.client import LLMClient, LLMError, cost_usd, parse_json_loose
from app.llm.prompts import RESUME_SYSTEM
from app.parsing.heuristic import parse_resume_heuristic
from app.parsing.schema import PARSED_FIELDS, ParsedResume
from app.skills.taxonomy import extract_skills, normalize_skill_list

log = logging.getLogger("matchlens.parse")


@dataclass
class ParseOutcome:
    parsed: ParsedResume
    parser: str  # llm | heuristic
    confidence: dict[str, str]
    calls: list[CallRecord] = field(default_factory=list)
    note: str | None = None


def _is_empty(v) -> bool:
    return v is None or v == [] or v == ""


def field_confidence(parsed: ParsedResume, raw_text: str, parser: str) -> dict[str, str]:
    """high = verified in the resume text; medium = present but unverified; missing = not found."""
    conf: dict[str, str] = {}
    text_l = raw_text.lower()
    in_text_skills = set(extract_skills(raw_text))
    for f in PARSED_FIELDS:
        v = getattr(parsed, f)
        if _is_empty(v):
            conf[f] = "missing"
        elif f == "skills":
            ratio = len([s for s in v if s in in_text_skills]) / len(v)
            conf[f] = "high" if ratio >= 0.9 else "medium" if ratio >= 0.6 else "low"
        elif f == "full_name":
            conf[f] = "high" if str(v).lower() in text_l else "low"
        elif f in ("preferred_roles", "preferred_locations", "salary_min_lpa", "remote_ok"):
            conf[f] = "medium"  # resumes rarely state preferences; always ask the user to confirm
        else:
            conf[f] = "high" if parser == "heuristic" else "medium"
    return conf


def parse_resume(raw_text: str, llm: LLMClient) -> ParseOutcome:
    calls: list[CallRecord] = []
    model = settings.llm_fast_model
    note = None
    try:
        res = llm.complete_json(system=RESUME_SYSTEM, user=raw_text[:12_000], model=model, purpose="resume_parse", max_tokens=1200)
        rec = CallRecord("resume_parse", model, "ok", res.tokens_in, res.tokens_out,
                         cost_usd(model, res.tokens_in, res.tokens_out), res.latency_ms)
        calls.append(rec)
        try:
            parsed = ParsedResume.model_validate(parse_json_loose(res.text))
        except (LLMError, ValidationError) as e:
            rec.status, rec.error = "invalid", str(e)[:300]
            raise
        parsed.skills = normalize_skill_list(parsed.skills)
        return ParseOutcome(parsed, "llm", field_confidence(parsed, raw_text, "llm"), calls)
    except LLMError as e:
        if not calls:
            calls.append(CallRecord("resume_parse", model, e.kind if e.kind != "malformed" else "error",
                                    latency_ms=e.latency_ms, error=str(e)[:300]))
        note = f"LLM parse failed ({e.kind}); used rule-based parser"
    except ValidationError:
        note = "LLM output did not match the schema; used rule-based parser"
    log.warning(note)
    parsed = parse_resume_heuristic(raw_text)
    return ParseOutcome(parsed, "heuristic", field_confidence(parsed, raw_text, "heuristic"), calls, note)
