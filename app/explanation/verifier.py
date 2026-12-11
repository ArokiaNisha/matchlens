"""Deterministic hallucination guardrail. The LLM output is accepted only if every claim checks out."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.explanation.evidence import NUMBER_RE, pack_ids
from app.explanation.schema import ExplanationModel
from app.skills.taxonomy import extract_skills


@dataclass
class VerifyResult:
    ok: bool
    violations: list[str] = field(default_factory=list)
    grounding_score: float = 0.0


def _norm_num(s: str) -> str:
    f = float(s)
    return str(int(f)) if f == int(f) else str(f)


def _check_text(text: str, allowed_skills: set[str], allowed_numbers: set[str], label: str) -> list[str]:
    problems = []
    for skill in extract_skills(text):
        if skill not in allowed_skills:
            problems.append(f"{label}: skill '{skill}' is not allowed here")
    for num in NUMBER_RE.findall(text):
        if _norm_num(num) not in allowed_numbers:
            problems.append(f"{label}: number '{num}' is not in the evidence pack")
    return problems


def verify_explanation(expl: ExplanationModel, pack: dict) -> VerifyResult:
    valid_ids = pack_ids(pack)
    matched = set(pack["matched_skills"])
    missing = set(pack["missing_skills"])
    numbers = set(pack["allowed_numbers"])
    title_skills = set(extract_skills(pack["job"]["title"]))  # the title is a pack fact, e.g. "Machine Learning Engineer"
    violations: list[str] = []
    claims_total = 1 + len(expl.strengths) + len(expl.gaps)
    claims_bad = 0

    problems = _check_text(expl.summary, matched | missing | title_skills, numbers, "summary")
    if problems:
        claims_bad += 1
        violations += problems

    for kind, claims, allowed in (("strength", expl.strengths, matched | title_skills), ("gap", expl.gaps, missing | title_skills)):
        for i, claim in enumerate(claims):
            label = f"{kind}[{i}]"
            problems = []
            unknown = [e for e in claim.evidence_ids if e not in valid_ids]
            if unknown:
                problems.append(f"{label}: unknown evidence ids {unknown}")
            problems += _check_text(claim.text, allowed, numbers, label)
            if problems:
                claims_bad += 1
                violations += problems

    grounding = (claims_total - claims_bad) / claims_total
    return VerifyResult(ok=not violations, violations=violations, grounding_score=round(grounding, 3))
