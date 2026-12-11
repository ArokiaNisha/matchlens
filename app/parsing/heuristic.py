"""Rule-based resume parser: offline fallback when the LLM fails, and the engine of the fake LLM."""

from __future__ import annotations

import re
from datetime import date

from app.parsing.schema import Education, Experience, ParsedResume
from app.skills.taxonomy import extract_skills

DEGREE_RE = re.compile(
    r"\b(B\.?\s?Tech|B\.?\s?E\.?|B\.?\s?Sc|BCA|M\.?\s?Tech|M\.?\s?Sc|MCA|MBA|Bachelor[^,\n]*|Master[^,\n]*)\b", re.I
)
TITLE_RE = re.compile(
    r"\b(intern|engineer|developer|analyst|scientist|sde|programmer|consultant|trainee)\b", re.I
)
YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b", re.I)
RANGE_RE = re.compile(
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?(20\d{2}|19\d{2})\s*[-–—to]+\s*"
    r"(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?(20\d{2}|19\d{2})|present|current|now)",
    re.I,
)


def _name(lines: list[str]) -> str | None:
    for ln in lines[:4]:
        s = ln.strip()
        if 2 <= len(s.split()) <= 4 and re.fullmatch(r"[A-Za-z .'-]+", s) and not TITLE_RE.search(s):
            return s.title() if s.isupper() else s
    return None


def _years(text: str, today: date) -> float | None:
    explicit = [float(m) for m in YEARS_RE.findall(text)]
    explicit = [y for y in explicit if y <= 40]
    if explicit:
        return max(explicit)
    total = 0.0
    for m in RANGE_RE.finditer(text):
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else today.year
        if 0 <= end - start <= 40:
            total += end - start
    return total or None


def parse_resume_heuristic(text: str, today: date | None = None) -> ParsedResume:
    today = today or date.today()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    education: list[Education] = []
    experience: list[Experience] = []
    for ln in lines:
        s = ln.strip(" -•*\t")
        if DEGREE_RE.search(s):
            year = re.search(r"\b(20\d{2}|19\d{2})\b", s)
            education.append(
                Education(degree=DEGREE_RE.search(s).group(0), institution=s[:120], year=int(year.group(1)) if year else None)
            )
        elif TITLE_RE.search(s) and len(s) < 120 and not s.lower().startswith(("skills", "objective")):
            experience.append(Experience(title=s[:100]))
    return ParsedResume(
        full_name=_name(lines),
        years_experience=_years(text, today),
        skills=extract_skills(text),
        education=education[:3],
        experience=experience[:5],
    )
