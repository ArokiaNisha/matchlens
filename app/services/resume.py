from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CandidateProfile, ExtractedProfileField, Resume
from app.db.session import SessionLocal
from app.errors import AppError
from app.llm.client import get_llm_client
from app.parsing.resume_parser import parse_resume
from app.parsing.schema import PARSED_FIELDS
from app.schemas import ProfileIn
from app.services.llm_log import persist_calls
from app.services.profile import apply_profile

log = logging.getLogger("matchlens.resume")


def create_resume(db: Session, profile: CandidateProfile, filename: str | None, raw_text: str) -> Resume:
    r = Resume(
        profile_id=profile.id, filename=filename, raw_text=raw_text,
        file_sha256=hashlib.sha256(raw_text.encode()).hexdigest(), status="uploaded",
    )
    db.add(r)
    db.commit()
    return r


def run_parse(resume_id: uuid.UUID, request_id: str | None = None) -> None:
    """Background task. Opens its own session; never raises (failures are recorded on the resume)."""
    db = SessionLocal()
    try:
        r = db.get(Resume, resume_id)
        if r is None:
            return
        r.status = "parsing"
        db.commit()
        try:
            outcome = parse_resume(r.raw_text, get_llm_client())
        except Exception as e:  # noqa: BLE001 - last-resort guard so the UI never spins forever
            log.exception("resume parse crashed")
            r.status, r.error = "failed", f"Unexpected error: {type(e).__name__}"
            db.commit()
            return
        rows = persist_calls(db, outcome.calls, request_id)
        r.llm_call_id = rows[0].id if rows else None
        for f in PARSED_FIELDS:
            value = getattr(outcome.parsed, f)
            if hasattr(value, "model_dump"):
                value = value.model_dump()
            elif isinstance(value, list):
                value = [v.model_dump() if hasattr(v, "model_dump") else v for v in value]
            existing = db.scalar(
                select(ExtractedProfileField).where(ExtractedProfileField.resume_id == r.id, ExtractedProfileField.field_path == f)
            )
            if existing:
                existing.llm_value, existing.llm_confidence = value, outcome.confidence[f]
            else:
                db.add(ExtractedProfileField(resume_id=r.id, field_path=f, llm_value=value, llm_confidence=outcome.confidence[f]))
        r.parser, r.error, r.status = outcome.parser, outcome.note, "parsed"
        r.parsed_at = datetime.now(UTC)
        db.commit()
    finally:
        db.close()


def extracted_as_profile(db: Session, resume: Resume) -> tuple[ProfileIn, dict[str, str]]:
    rows = db.scalars(select(ExtractedProfileField).where(ExtractedProfileField.resume_id == resume.id)).all()
    values = {r.field_path: (r.user_value if r.user_value is not None else r.llm_value) for r in rows}
    conf = {r.field_path: r.llm_confidence for r in rows}
    data = ProfileIn(
        full_name=values.get("full_name"), years_experience=values.get("years_experience"),
        education=values.get("education") or [], experience=values.get("experience") or [],
        skills=values.get("skills") or [], preferred_roles=values.get("preferred_roles") or [],
        preferred_locations=values.get("preferred_locations") or [],
        remote_ok=True if values.get("remote_ok") is None else bool(values["remote_ok"]),
        salary_min_lpa=values.get("salary_min_lpa"),
    )
    return data, conf


def apply_review(db: Session, resume: Resume, profile: CandidateProfile, data: ProfileIn) -> int:
    """Store LLM-vs-user diffs per field (future parsing eval data), then update the profile."""
    if resume.profile_id != profile.id:
        raise AppError(403, "forbidden", "Not your resume.")
    rows = {
        r.field_path: r
        for r in db.scalars(select(ExtractedProfileField).where(ExtractedProfileField.resume_id == resume.id))
    }
    final = data.model_dump()
    corrected = 0
    for f in PARSED_FIELDS:
        row = rows.get(f)
        if row is None:
            continue
        new = final.get(f)
        row.user_value = new
        row.was_corrected = _norm(new) != _norm(row.llm_value)
        corrected += int(row.was_corrected)
    resume.status = "reviewed"
    apply_profile(db, profile, data)
    return corrected


def _norm(v):
    if v in (None, "", []):
        return None
    if isinstance(v, list):
        return [(_norm(x) if not isinstance(x, str) else x.strip().lower()) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items() if x not in (None, "")}
    if isinstance(v, str):
        return v.strip().lower()
    return v
