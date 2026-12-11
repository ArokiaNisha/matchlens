from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CandidateProfile, User
from app.ranking.types import CandidateView
from app.retrieval.embedder import Embedder
from app.schemas import ProfileIn
from app.skills.taxonomy import canonicalize


def get_profile(db: Session, user: User) -> CandidateProfile:
    p = db.scalar(select(CandidateProfile).where(CandidateProfile.user_id == user.id))
    if p is None:  # defensive: registration always creates one
        p = CandidateProfile(user_id=user.id)
        db.add(p)
        db.flush()
    return p


def clean_skills(raw: list[str]) -> list[str]:
    """Canonical names for known skills; unknown free text is kept (lowercased) but cannot match."""
    out: list[str] = []
    for s in raw:
        s = s.strip()
        if not s:
            continue
        c = canonicalize(s) or s.lower()
        if c not in out:
            out.append(c)
    return out


def _clean_list(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i.strip() for i in items if i and i.strip()))


def profile_to_in(p: CandidateProfile) -> ProfileIn:
    return ProfileIn(
        full_name=p.full_name, years_experience=p.years_experience, education=p.education or [],
        experience=p.experience or [], skills=p.skills or [], preferred_roles=p.preferred_roles or [],
        preferred_locations=p.preferred_locations or [], remote_ok=p.remote_ok, salary_min_lpa=p.salary_min_lpa,
        salary_floor_hard=p.salary_floor_hard, authorized_countries=p.authorized_countries or ["India"],
    )


def apply_profile(db: Session, p: CandidateProfile, data: ProfileIn) -> CandidateProfile:
    new = data.model_copy(update={
        "skills": clean_skills(data.skills),
        "preferred_roles": _clean_list(data.preferred_roles),
        "preferred_locations": _clean_list(data.preferred_locations),
        "authorized_countries": _clean_list(data.authorized_countries) or ["India"],
    })
    if new != profile_to_in(p):
        for k, v in new.model_dump().items():
            setattr(p, k, v)
        p.version = (p.version or 0) + 1
    db.commit()
    return p


def profile_view(p: CandidateProfile) -> CandidateView:
    d = profile_to_in(p).model_dump()
    return CandidateView.from_dict(d)


def ensure_embedding(db: Session, p: CandidateProfile, embedder: Embedder) -> list[float]:
    """Re-embed only when the profile's embedding text changed (hash-keyed cache)."""
    view = profile_view(p)
    h = view.text_hash() + ":" + embedder.name
    if p.embedding is None or p.embedding_hash != h:
        p.profile_text = view.text()
        p.embedding = embedder.embed_queries([p.profile_text])[0]
        p.embedding_hash = h
        db.commit()
    return list(p.embedding)


def is_complete(p: CandidateProfile) -> bool:
    return bool(p.skills)


# --- form <-> structure helpers for the server-rendered UI --------------------------------

def education_to_lines(items: list[dict]) -> str:
    return "\n".join(
        " | ".join(str(i.get(k) or "") for k in ("degree", "field", "institution", "year")) for i in items
    )


def education_from_lines(text: str) -> list[dict]:
    out = []
    for ln in text.splitlines():
        parts = [x.strip() for x in ln.split("|")]
        if not any(parts):
            continue
        parts += [""] * (4 - len(parts))
        year = int(parts[3]) if parts[3].isdigit() else None
        out.append({"degree": parts[0] or None, "field": parts[1] or None, "institution": parts[2] or None, "year": year})
    return out[:10]


def experience_to_lines(items: list[dict]) -> str:
    return "\n".join(
        " | ".join(str(i.get(k) or "") for k in ("title", "company", "start", "end", "summary")) for i in items
    )


def experience_from_lines(text: str) -> list[dict]:
    out = []
    for ln in text.splitlines():
        parts = [x.strip() for x in ln.split("|")]
        if not any(parts):
            continue
        parts += [""] * (5 - len(parts))
        out.append({k: (v or None) for k, v in zip(("title", "company", "start", "end", "summary"), parts[:5])})
    return out[:15]


def split_csv(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").replace("\n", ",").split(",") if x.strip()]
