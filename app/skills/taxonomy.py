"""One canonical skill vocabulary used by the parser, ranking, verifier and job generator.

Overlap between a candidate and a job is exact set math over canonical names, which keeps
the skill feature explainable and the explanation verifier deterministic.
"""

from __future__ import annotations

import re

SKILLS: dict[str, list[str]] = {
    # languages
    "python": [], "java": [], "javascript": ["js", "ecmascript"], "typescript": ["ts"],
    "go": ["golang"], "c++": ["cpp"], "c#": ["csharp"], "kotlin": [], "swift": [], "sql": [],
    "r": [], "scala": [], "rust": [], "php": [], "ruby": [], "bash": ["shell scripting"],
    # backend
    "fastapi": [], "django": [], "flask": [], "spring boot": ["springboot", "spring"],
    "node.js": ["nodejs", "node js", "node"], "express": ["express.js", "expressjs"],
    "rest apis": ["rest api", "restful api", "restful apis"], "graphql": [], "microservices": [],
    "grpc": [],
    # frontend
    "react": ["reactjs", "react.js"], "next.js": ["nextjs"], "vue": ["vue.js", "vuejs"],
    "angular": [], "html": ["html5"], "css": ["css3"], "tailwind": ["tailwindcss"], "redux": [],
    # data / ml
    "pandas": [], "numpy": [], "scikit-learn": ["sklearn", "scikit learn"], "pytorch": [],
    "tensorflow": [], "machine learning": ["ml"], "deep learning": [],
    "nlp": ["natural language processing"],
    "llms": ["llm", "large language models", "large language model"],
    "data visualization": ["data visualisation"], "tableau": [], "power bi": ["powerbi"],
    "excel": ["ms excel", "microsoft excel"], "statistics": [], "spark": ["pyspark", "apache spark"],
    "airflow": ["apache airflow"], "dbt": [], "etl": [], "data modeling": ["data modelling"],
    "mlops": [],
    # infra
    "docker": [], "kubernetes": ["k8s"], "aws": ["amazon web services"], "gcp": ["google cloud"],
    "azure": [], "terraform": [], "ci/cd": ["cicd", "ci cd"], "linux": [], "git": [],
    "jenkins": [], "github actions": [], "prometheus": [], "grafana": [],
    # datastores
    "postgresql": ["postgres"], "mysql": [], "mongodb": ["mongo"], "redis": [], "kafka": ["apache kafka"],
    "rabbitmq": [], "elasticsearch": [],
    # mobile
    "android": [], "ios": [], "flutter": [], "react native": [],
    # other
    "pytest": [], "selenium": [], "agile": ["scrum"], "system design": [], "data structures": [],
    "algorithms": [], "figma": [],
}

# Single letters / common words: only matched in list context ("Python, Go, SQL"), case-sensitive.
AMBIGUOUS = {"go": "Go", "r": "R"}

_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in SKILLS.items():
    _ALIAS_TO_CANON[_canon] = _canon
    for _a in _aliases:
        _ALIAS_TO_CANON[_a.lower()] = _canon

_PATTERNS: dict[str, re.Pattern[str]] = {}
for _canon, _aliases in SKILLS.items():
    if _canon in AMBIGUOUS:
        _names = [a for a in _aliases if a.lower() not in {"go", "r"}]
    else:
        _names = [_canon, *_aliases]
    if not _names:
        continue
    _alt = "|".join(re.escape(n) for n in sorted(_names, key=len, reverse=True))
    _PATTERNS[_canon] = re.compile(rf"(?<![A-Za-z0-9+#.])(?:{_alt})(?![A-Za-z0-9+#])", re.IGNORECASE)

_AMBIGUOUS_PATTERNS = {
    canon: re.compile(rf"(?:^|[,/|•:;]\s*)({re.escape(token)})(?:\s*[,/|;]|\s*$)", re.MULTILINE)
    for canon, token in AMBIGUOUS.items()
}


def canonicalize(raw: str) -> str | None:
    """Map a free-text skill ("Postgres", "JS") to its canonical name, or None if unknown."""
    key = re.sub(r"\s+", " ", raw.strip().lower())
    if key in _ALIAS_TO_CANON:
        return _ALIAS_TO_CANON[key]
    if raw.strip() in AMBIGUOUS.values():
        return next(c for c, t in AMBIGUOUS.items() if t == raw.strip())
    return None


def extract_skills(text: str) -> list[str]:
    """Canonical skills mentioned in text, ordered by first occurrence."""
    found: list[tuple[int, str]] = []
    for canon, pat in _PATTERNS.items():
        m = pat.search(text)
        if m:
            found.append((m.start(), canon))
    for canon, pat in _AMBIGUOUS_PATTERNS.items():
        m = pat.search(text)
        if m:
            found.append((m.start(1), canon))
    return [c for _, c in sorted(found)]


def normalize_skill_list(raw_skills: list[str]) -> list[str]:
    """Canonicalize, drop unknowns, dedupe, keep order."""
    out: list[str] = []
    for s in raw_skills:
        c = canonicalize(s)
        if c and c not in out:
            out.append(c)
    return out


_FTS_SPECIAL = {"c++": "cpp", "c#": "csharp", "node.js": "nodejs", "next.js": "nextjs", "ci/cd": "cicd"}


def fts_token(skill: str) -> str:
    """Single alphanumeric token for a skill, identical on the index and query side."""
    s = skill.lower()
    return _FTS_SPECIAL.get(s) or re.sub(r"[^a-z0-9]", "", s)
