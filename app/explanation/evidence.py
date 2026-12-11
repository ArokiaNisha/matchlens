"""Evidence pack: the only facts an explanation may use, each with an ID the LLM must cite."""

from __future__ import annotations

import hashlib
import json
import re

from app.llm.prompts import PROMPT_VERSION


def _num_strs(*values) -> set[str]:
    out: set[str] = set()
    for v in values:
        if v is None:
            continue
        f = float(v)
        out.add(str(int(f)) if f == int(f) else str(f))
    return out


def build_evidence_pack(
    *,
    cand_skills: list[str],
    cand_years: float | None,
    preferred_roles: list[str],
    job: dict,
    matched: list[str],
    missing: list[str],
    fit: dict[str, str],
) -> dict:
    required = job["required_skills"]
    nice = job["nice_skills"]
    cand = {f"c.skill.{i + 1}": s for i, s in enumerate(cand_skills)}
    req = {f"j.req.{i + 1}": s for i, s in enumerate(required)}
    nic = {f"j.nice.{i + 1}": s for i, s in enumerate(nice)}
    salary = None
    if job.get("salary_min_lpa") is not None and job.get("salary_max_lpa") is not None:
        salary = f"{job['salary_min_lpa']:g}-{job['salary_max_lpa']:g} LPA"
    matched_req = [s for s in required if s in matched]
    facts = {
        "f.counts": f"matched {len(matched_req)} of {len(required)} required skills",
        "f.location": fit.get("location", "unknown"),
        "f.salary": fit.get("salary", "unknown"),
        "f.role": fit.get("role", "unknown"),
        "f.seniority": fit.get("seniority", "unknown"),
    }
    numbers = _num_strs(
        cand_years, job.get("min_years"), job.get("max_years"), job.get("salary_min_lpa"),
        job.get("salary_max_lpa"), len(matched_req), len(required), len(missing),
    )
    return {
        "candidate": {"skills": cand, "years_experience": cand_years, "preferred_roles": preferred_roles},
        "job": {
            "title": job["title"], "company": job["company"], "required": req, "nice": nic,
            "min_years": job.get("min_years"), "max_years": job.get("max_years"),
            "city": job.get("city"), "remote_type": job.get("remote_type"), "salary_range": salary,
        },
        "matched_skills": matched,
        "missing_skills": missing,
        "facts": facts,
        "allowed_numbers": sorted(numbers),
    }


def pack_ids(pack: dict) -> set[str]:
    ids = set(pack["candidate"]["skills"]) | set(pack["job"]["required"]) | set(pack["job"]["nice"])
    return ids | set(pack["facts"])


def evidence_ids_for(pack: dict, skill: str) -> list[str]:
    """Evidence IDs (candidate side and job side) that mention a skill."""
    ids = [k for k, v in pack["candidate"]["skills"].items() if v == skill]
    ids += [k for k, v in pack["job"]["required"].items() if v == skill]
    ids += [k for k, v in pack["job"]["nice"].items() if v == skill]
    return ids


def cache_key(pack: dict, model: str) -> str:
    """Explanations are cached by content, so a changed profile or job automatically misses."""
    blob = json.dumps({"pack": pack, "model": model, "prompt": PROMPT_VERSION}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
