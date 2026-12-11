"""Deterministic fallback explanation. Always passes the verifier by construction."""

from __future__ import annotations

from app.explanation.evidence import evidence_ids_for
from app.explanation.schema import Claim, ExplanationModel


def template_explanation(pack: dict) -> ExplanationModel:
    matched = pack["matched_skills"]
    missing = pack["missing_skills"]
    counts = pack["facts"]["f.counts"]  # "matched X of Y required skills"
    parts = counts.split()
    n_match, n_req = int(parts[1]), int(parts[3])

    summary = f"{counts[0].upper()}{counts[1:]}"
    if matched:
        summary += f" ({', '.join(matched[:4])})"
    if missing:
        summary += f"; not yet covered: {', '.join(missing[:3])}"
    summary += "."

    strengths: list[Claim] = []
    if matched:
        ids: list[str] = []
        for s in matched[:4]:
            ids += evidence_ids_for(pack, s)
        strengths.append(Claim(text=f"Your skills overlap with this job: {', '.join(matched[:4])}.", evidence_ids=ids[:8]))
    else:
        strengths.append(Claim(text="Matched on overall profile similarity rather than listed skills.", evidence_ids=["f.counts"]))

    gaps: list[Claim] = []
    if missing:
        ids = []
        for s in missing[:3]:
            ids += evidence_ids_for(pack, s)
        gaps.append(Claim(text=f"Required here but not on your profile: {', '.join(missing[:3])}.", evidence_ids=ids[:8]))

    coverage = n_match / n_req if n_req else 0.0
    confidence = "high" if coverage >= 0.7 else "medium" if coverage >= 0.4 else "low"
    return ExplanationModel(summary=summary[:280], strengths=strengths, gaps=gaps, confidence=confidence)
