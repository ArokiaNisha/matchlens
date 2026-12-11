"""Pure feature functions. Each returns a value in [0, 1] (or a label) and is unit-tested in isolation."""

from __future__ import annotations

from datetime import date


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def calibrate(cos: float, lo: float, hi: float) -> float:
    """Map raw cosine to [0, 1] with fixed bounds so scores are comparable across requests."""
    return clip01((cos - lo) / (hi - lo)) if hi > lo else 0.0


def skill_overlap(cand: list[str], required: list[str], nice: list[str]) -> tuple[float, list[str], list[str]]:
    """Return (coverage, matched, missing_required). Nice-to-have skills count at half weight."""
    cs = set(cand)
    matched_req = [s for s in required if s in cs]
    matched_nice = [s for s in nice if s in cs]
    denom = len(required) + 0.5 * len(nice)
    cov = (len(matched_req) + 0.5 * len(matched_nice)) / denom if denom else 0.0
    return cov, matched_req + matched_nice, [s for s in required if s not in cs]


def required_coverage(cand: list[str], required: list[str]) -> float:
    return len({s for s in required if s in set(cand)}) / len(required) if required else 0.0


def seniority_fit(years: float, min_y: float, max_y: float) -> float:
    """1 inside the job's range. Overqualified is penalised less than underqualified."""
    if min_y <= years <= max_y:
        return 1.0
    if years > max_y:
        return max(0.3, 1.0 - 0.08 * (years - max_y))
    return clip01(1.0 - 0.25 * (min_y - years))


def location_fit(city: str, remote_type: str, preferred: list[str], remote_ok: bool) -> float:
    pref = {p.lower() for p in preferred}
    if not pref:
        return 0.7 if remote_ok or remote_type != "remote" else 0.5
    if city.lower() in pref:
        return 1.0
    if remote_type == "remote" and remote_ok:
        return 0.7
    return 0.0


def salary_fit(job_min: float | None, job_max: float | None, want: float | None) -> float:
    if want is None or job_max is None:
        return 0.5  # unknown: neutral
    if job_max >= want:
        return 1.0
    return clip01(1.0 - 2.0 * (want - job_max) / want)


def recency(posted: date, now: date, half_life_days: float = 30.0) -> float:
    age = max(0, (now - posted).days)
    return 0.5 ** (age / half_life_days)


def label_from_score(x: float, known: bool = True) -> str:
    if not known:
        return "unknown"
    return "match" if x >= 0.8 else "partial" if x >= 0.4 else "mismatch"
