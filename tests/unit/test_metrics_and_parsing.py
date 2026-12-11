import pytest

from app.evaluation import metrics as M
from app.llm.fake import FakeLLMClient
from app.parsing.heuristic import parse_resume_heuristic
from app.parsing.resume_parser import field_confidence, parse_resume
from app.parsing.text_extract import UnsupportedFile, extract_text
from app.services.profile import education_from_lines, education_to_lines, experience_from_lines, split_csv

RESUME = """Asha Verma
Backend Engineer Intern at Acme Labs
B.Tech Computer Science, Example Institute, 2024
Skills: Python, FastAPI, Postgres, Docker, Go, R
Built REST APIs. 1.5 years of experience.
"""


def test_precision_recall_ndcg_on_a_known_ranking():
    labels = {"a": 2, "b": 0, "c": 1, "d": 2, "e": 0}
    ranked = ["a", "b", "c", "d", "e"]
    assert M.precision_at_k(ranked, labels, 5) == pytest.approx(0.4)
    assert M.precision_at_k(ranked, labels, 5, min_label=1) == pytest.approx(0.6)
    assert M.recall_at_k(ranked, labels, 2) == pytest.approx(0.5)
    assert M.recall_at_k(["x"], {"x": 0}, 5) is None
    ideal = M.ndcg_at_k(["a", "d", "c", "b", "e"], labels, 5)
    assert ideal == pytest.approx(1.0) and M.ndcg_at_k(ranked, labels, 5) < 1.0


def test_unlabeled_items_count_as_irrelevant_and_are_reported():
    assert M.precision_at_k(["a", "zz"], {"a": 2}, 2) == 0.5
    assert M.unlabeled_at_k(["a", "zz", "yy"], {"a": 2}, 3) == 2


def test_bootstrap_is_deterministic_and_paired_diff_is_signed():
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    assert M.bootstrap_ci(vals, seed=1) == M.bootstrap_ci(vals, seed=1)
    lo, hi = M.bootstrap_ci(vals, seed=1)
    assert lo <= 0.6 <= hi
    a = {"p1": 0.2, "p2": 0.3, "p3": 0.4, "p4": 0.2}
    b = {k: v + 0.2 for k, v in a.items()}
    d = M.paired_bootstrap_diff(a, b)
    assert d["mean_diff"] == pytest.approx(0.2) and d["ci_low"] > 0 and d["n"] == 4
    assert M.paired_bootstrap_diff({}, {})["n"] == 0


def test_cohens_kappa():
    assert M.cohens_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert M.cohens_kappa([0, 1, 2, 2], [2, 2, 0, 0]) < 0.1
    assert M.cohens_kappa([], []) is None


def test_heuristic_parser_extracts_and_leaves_unknowns_null():
    p = parse_resume_heuristic(RESUME)
    assert p.full_name == "Asha Verma"
    assert p.skills[:4] == ["python", "fastapi", "postgresql", "docker"] and "go" in p.skills
    assert p.years_experience == 1.5
    assert p.education and p.education[0].year == 2024
    assert p.preferred_roles == [] and p.salary_min_lpa is None and p.remote_ok is None


def test_confidence_flags_missing_and_unverified():
    p = parse_resume_heuristic(RESUME)
    conf = field_confidence(p, RESUME, "heuristic")
    assert conf["skills"] == "high" and conf["preferred_roles"] == "missing" and conf["salary_min_lpa"] == "missing"
    p.skills.append("kubernetes")  # not in the resume text
    assert field_confidence(p, RESUME, "llm")["skills"] in ("medium", "low")


@pytest.mark.parametrize("mode", ["malformed", "timeout", "rate_limit"])
def test_parse_falls_back_to_rules_when_llm_fails(mode):
    out = parse_resume(RESUME, FakeLLMClient(mode))
    assert out.parser == "heuristic" and out.note and "python" in out.parsed.skills
    assert out.calls and out.calls[0].status != "ok"


def test_parse_happy_path_normalizes_skills():
    out = parse_resume(RESUME, FakeLLMClient())
    assert out.parser == "llm" and out.parsed.skills[0] == "python"


def test_text_extraction_guards():
    assert extract_text("a.txt", ("hello world " * 10).encode()).startswith("hello")
    with pytest.raises(UnsupportedFile):
        extract_text("a.exe", b"x" * 100)
    with pytest.raises(UnsupportedFile):
        extract_text("a.txt", b"too short")
    with pytest.raises(UnsupportedFile):
        extract_text("broken.pdf", b"%PDF-not really")


def test_form_helpers_round_trip():
    edu = [{"degree": "B.Tech", "field": "CS", "institution": "X", "year": 2024}]
    assert education_from_lines(education_to_lines(edu)) == edu
    assert experience_from_lines("Dev | Acme | 2022 | 2024 | Built things")[0]["company"] == "Acme"
    assert split_csv(" a, b ,,c\nd") == ["a", "b", "c", "d"]
