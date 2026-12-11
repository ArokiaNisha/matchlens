"""Hard filters as SQL predicates. Constraints are never embedded: a vector cannot guarantee them."""

from __future__ import annotations

from sqlalchemy import and_, or_

from app.db.models import Job
from app.ranking.types import CandidateView

# Order in which filters are dropped when too few candidates survive.
RELAXATION_ORDER = ["salary", "location", "skills", "experience"]


def relaxation_levels() -> list[list[str]]:
    """[[], [salary], [salary, location], ...]: cumulative sets of relaxed filters."""
    return [RELAXATION_ORDER[:i] for i in range(len(RELAXATION_ORDER) + 1)]


def build_conditions(cand: CandidateView, relaxed: list[str], remote_only: bool = False, slack_years: float = 1.0) -> list:
    """SQLAlchemy conditions for the hard filters, minus any that are relaxed."""
    conds = []
    # Work authorization is never relaxed: showing jobs a person cannot legally take is a bug, not a trade-off.
    countries = cand.authorized_countries or ["India"]
    conds.append(or_(Job.country.in_(countries), Job.visa_sponsorship.is_(True)))
    if remote_only:
        conds.append(Job.remote_type == "remote")
    if "experience" not in relaxed:
        conds.append(Job.min_years <= cand.years + slack_years)
    if "location" not in relaxed and cand.preferred_locations:
        loc = Job.city.in_(cand.preferred_locations)
        conds.append(or_(loc, and_(Job.remote_type == "remote", Job.country.in_(countries))) if cand.remote_ok else loc)
    if "salary" not in relaxed and cand.salary_floor_hard and cand.salary_min_lpa:
        conds.append(Job.salary_max_lpa >= cand.salary_min_lpa)
    if "skills" not in relaxed and cand.skills:
        conds.append(Job.required_skills.overlap(cand.skills))
    return conds
