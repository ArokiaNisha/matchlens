from datetime import date, timedelta

import pytest

from app.ranking import features as F
from app.ranking.scorer import DEFAULT_PARAMS, DEFAULT_WEIGHTS, default_configs, score_jobs
from app.ranking.types import CandidateView, JobView, RankingConfigModel
from app.retrieval.search import rrf_fuse

NOW = date(2026, 12, 1)


def job(i, required, nice=(), city="Pune", remote="onsite", smin=8, smax=14, mn=0, mx=2, age=5, title="Backend Engineer"):
    return JobView(id=i, title=title, company="Acme", city=city, country="India", remote_type=remote,
                   required=list(required), nice=list(nice), min_years=mn, max_years=mx, salary_min=smin,
                   salary_max=smax, posted_at=NOW - timedelta(days=age))


def cand(**kw):
    base = dict(skills=["python", "sql"], years=1, preferred_roles=["Backend Engineer"], preferred_locations=["Pune"])
    base.update(kw)
    return CandidateView(**base)


def test_skill_overlap_counts_nice_at_half_weight():
    cov, matched, missing = F.skill_overlap(["python", "docker"], ["python", "sql"], ["docker", "aws"])
    assert matched == ["python", "docker"] and missing == ["sql"]
    assert cov == pytest.approx((1 + 0.5) / (2 + 1.0))


def test_seniority_penalises_underqualified_more_than_overqualified():
    assert F.seniority_fit(1, 0, 2) == 1.0
    assert F.seniority_fit(4, 0, 2) > F.seniority_fit(0, 3, 5)
    assert 0.3 <= F.seniority_fit(20, 0, 2) <= 1.0


def test_location_salary_recency_bounds():
    assert F.location_fit("Pune", "onsite", ["Pune"], True) == 1.0
    assert F.location_fit("Delhi", "remote", ["Pune"], True) == 0.7
    assert F.location_fit("Delhi", "onsite", ["Pune"], True) == 0.0
    assert F.salary_fit(8, 14, 10) == 1.0 and F.salary_fit(8, 14, None) == 0.5
    assert F.salary_fit(4, 6, 12) == 0.0
    assert F.recency(NOW, NOW) == 1.0 and F.recency(NOW - timedelta(days=30), NOW) == pytest.approx(0.5)


def test_calibrate_is_clipped_and_stable_across_inputs():
    assert F.calibrate(0.9, 0.45, 0.85) == 1.0 and F.calibrate(0.1, 0.45, 0.85) == 0.0
    assert F.calibrate(0.65, 0.45, 0.85) == pytest.approx(0.5)


def hybrid():
    return default_configs()[1]


def test_more_matching_skills_rank_higher_all_else_equal():
    c = cand()
    jobs = [job("a", ["python", "sql", "java", "go"]), job("b", ["python", "sql"])]
    sem = {"a": 0.6, "b": 0.6}
    out = score_jobs(c, jobs, sem, sem, hybrid(), NOW, "hash")
    assert [s.job.id for s in out] == ["b", "a"]


def test_weights_are_configurable_and_change_ranking():
    c = cand(skills=["python"])
    jobs = [job("sem_high", ["python", "java", "go", "rust"]), job("skill_high", ["python"])]
    sem = {"sem_high": 0.5, "skill_high": 0.1}
    role = {"sem_high": 0.5, "skill_high": 0.1}
    w_sem = RankingConfigModel(name="s", weights={**DEFAULT_WEIGHTS, "semantic": 5.0, "skill": 0.0}, params=DEFAULT_PARAMS)
    w_skill = RankingConfigModel(name="k", weights={**DEFAULT_WEIGHTS, "semantic": 0.0, "skill": 5.0}, params=DEFAULT_PARAMS)
    assert score_jobs(c, jobs, sem, role, w_sem, NOW, "hash")[0].job.id == "sem_high"
    assert score_jobs(c, jobs, sem, role, w_skill, NOW, "hash")[0].job.id == "skill_high"


def test_breakdown_is_returned_and_score_is_weighted_sum():
    c = cand()
    out = score_jobs(c, [job("a", ["python", "sql"])], {"a": 0.65}, {"a": 0.65}, hybrid(), NOW, "hash")[0]
    assert set(out.features) == set(DEFAULT_WEIGHTS)
    expected = 100 * sum(DEFAULT_WEIGHTS[k] * out.features[k] for k in DEFAULT_WEIGHTS) / sum(DEFAULT_WEIGHTS.values())
    assert out.score == pytest.approx(expected, abs=0.02)


def test_min_skill_fraction_drops_unrelated_jobs_but_baseline_keeps_ordering():
    c = cand(skills=["python"])
    jobs = [job("x", ["java", "go", "rust", "kotlin"]), job("y", ["python", "sql"])]
    out = score_jobs(c, jobs, {"x": 0.9, "y": 0.5}, {}, hybrid(), NOW, "hash")
    assert [s.job.id for s in out] == ["y"]
    base = default_configs()[0]
    assert [s.job.id for s in score_jobs(c, jobs, {}, {}, base, NOW, "hash")] == ["y", "x"]


def test_ties_break_deterministically_on_recency_then_id():
    c = cand(skills=["python"])
    jobs = [job("b", ["python"], age=10), job("a", ["python"], age=10), job("c", ["python"], age=1)]
    base = default_configs()[0]
    assert [s.job.id for s in score_jobs(c, jobs, {}, {}, base, NOW, "hash")] == ["c", "a", "b"]


def test_fit_labels_reflect_constraints():
    c = cand(salary_min_lpa=20)
    s = score_jobs(c, [job("a", ["python"], city="Delhi", smin=5, smax=8)], {"a": 0.6}, {"a": 0.6}, hybrid(), NOW, "hash")[0]
    assert s.fit["location"] == "mismatch" and s.fit["salary"] == "mismatch"


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf_fuse([["b", "a", "c"], ["b", "c", "d"]])
    assert fused[0] == "b" and set(fused) == {"a", "b", "c", "d"}
    assert rrf_fuse([[], []]) == []
