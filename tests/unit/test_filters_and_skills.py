from sqlalchemy.dialects import postgresql

from app.ranking.types import CandidateView
from app.retrieval.filters import RELAXATION_ORDER, build_conditions, relaxation_levels
from app.retrieval.search import build_tsquery
from app.skills.taxonomy import canonicalize, extract_skills, fts_token, normalize_skill_list


def sql(conds):
    return " AND ".join(str(c.compile(dialect=postgresql.dialect())) for c in conds)


def cand(**kw):
    base = dict(skills=["python"], years=2, preferred_locations=["Pune"], salary_min_lpa=10, salary_floor_hard=True)
    base.update(kw)
    return CandidateView(**base)


def test_all_filters_present_by_default():
    s = sql(build_conditions(cand(), []))
    assert "jobs.country IN" in s and "visa_sponsorship" in s  # work authorization
    assert "jobs.min_years <=" in s
    assert "jobs.city IN" in s
    assert "salary_max_lpa >=" in s
    assert "required_skills &&" in s


def test_relaxation_removes_filters_in_order_but_never_work_authorization():
    levels = relaxation_levels()
    assert levels[0] == [] and levels[-1] == RELAXATION_ORDER
    s = sql(build_conditions(cand(), RELAXATION_ORDER))
    assert "salary_max_lpa" not in s and "jobs.city" not in s and "&&" not in s and "min_years" not in s
    assert "jobs.country IN" in s


def test_soft_salary_is_not_filtered_and_remote_only_is():
    assert "salary_max_lpa" not in sql(build_conditions(cand(salary_floor_hard=False), []))
    assert "remote_type =" in sql(build_conditions(cand(), [], remote_only=True))


def test_remote_ok_allows_remote_jobs_outside_preferred_cities():
    assert "remote_type" in sql(build_conditions(cand(remote_ok=True), []))
    assert "remote_type" not in sql(build_conditions(cand(remote_ok=False), []))


def test_taxonomy_aliases_and_word_boundaries():
    assert canonicalize("Postgres") == "postgresql" and canonicalize("JS") == "javascript" and canonicalize("k8s") == "kubernetes"
    assert extract_skills("Built APIs with Python, FastAPI and Postgres; some JavaScript") == ["python", "fastapi", "postgresql", "javascript"]
    assert "java" not in extract_skills("Strong JavaScript skills")
    assert extract_skills("Languages: Python, Go, R") == ["python", "go", "r"]
    assert "go" not in extract_skills("I like to go to work and learn more")
    assert "c++" in extract_skills("C++ and C# developer") and "c#" in extract_skills("C++ and C# developer")


def test_normalize_drops_unknown_and_dedupes():
    assert normalize_skill_list(["Python", "python", "Postgres", "underwater basket weaving"]) == ["python", "postgresql"]


def test_tsquery_is_injection_safe_and_consistent_with_index_tokens():
    q = build_tsquery(["c++", "node.js", "ci/cd", "bad'); drop table jobs;--"], ["Backend Engineer"])
    assert "cpp" in q and "nodejs" in q and "cicd" in q
    assert "'" not in q and ";" not in q and "(" in q  # role phrase is grouped
    assert fts_token("c#") == "csharp"
    assert build_tsquery([], []) == ""
