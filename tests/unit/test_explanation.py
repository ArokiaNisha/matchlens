import json

import pytest

from app.explanation.evidence import build_evidence_pack, pack_ids
from app.explanation.generator import explain_from_cache, generate_explanation
from app.explanation.schema import Claim, ExplanationModel
from app.explanation.template import template_explanation
from app.explanation.verifier import verify_explanation
from app.llm.fake import FakeLLMClient

JOB = {"title": "Backend Engineer", "company": "Acme", "required_skills": ["python", "fastapi", "docker", "aws"],
       "nice_skills": ["kafka"], "min_years": 0, "max_years": 2, "city": "Pune", "remote_type": "hybrid",
       "salary_min_lpa": 10, "salary_max_lpa": 16}


@pytest.fixture()
def pack():
    return build_evidence_pack(cand_skills=["python", "fastapi", "sql"], cand_years=1.5, preferred_roles=["Backend Engineer"],
                               job=JOB, matched=["python", "fastapi"], missing=["docker", "aws"],
                               fit={"location": "match", "salary": "match", "role": "match", "seniority": "match"})


def good():
    return ExplanationModel(
        summary="You match 2 of 4 required skills for this role.",
        strengths=[Claim(text="You already use python and fastapi.", evidence_ids=["c.skill.1", "j.req.1"])],
        gaps=[Claim(text="docker is required but not on your profile.", evidence_ids=["j.req.3"])],
        confidence="medium",
    )


def test_grounded_explanation_passes(pack):
    r = verify_explanation(good(), pack)
    assert r.ok and r.grounding_score == 1.0


def test_unknown_evidence_id_is_rejected(pack):
    e = good()
    e.strengths[0].evidence_ids = ["c.skill.99"]
    r = verify_explanation(e, pack)
    assert not r.ok and "unknown evidence ids" in r.violations[0] and r.grounding_score < 1


def test_invented_skill_is_rejected_even_with_valid_ids(pack):
    e = good()
    e.strengths[0].text = "You have deep kubernetes experience."
    r = verify_explanation(e, pack)
    assert not r.ok and any("kubernetes" in v for v in r.violations)


def test_skill_in_wrong_bucket_is_rejected(pack):
    e = good()
    e.strengths[0].text = "You already use docker."  # docker is missing, not matched
    assert not verify_explanation(e, pack).ok
    e = good()
    e.gaps[0].text = "python is required but missing."  # python is matched
    assert not verify_explanation(e, pack).ok


def test_invented_number_is_rejected_but_pack_numbers_are_allowed(pack):
    e = good()
    e.summary = "You have 7 years of relevant experience."
    assert not verify_explanation(e, pack).ok
    e.summary = "You match 2 of 4 required skills; role wants 0-2 years."
    assert verify_explanation(e, pack).ok


def test_template_always_passes_verifier(pack):
    t = template_explanation(pack)
    assert verify_explanation(t, pack).ok
    assert "python" in t.summary and "docker" in t.summary


def test_template_handles_no_overlap_and_no_gaps():
    p = build_evidence_pack(cand_skills=["rust"], cand_years=0, preferred_roles=[], job=JOB, matched=[],
                            missing=JOB["required_skills"], fit={})
    assert verify_explanation(template_explanation(p), p).ok
    p2 = build_evidence_pack(cand_skills=JOB["required_skills"], cand_years=1, preferred_roles=[], job=JOB,
                             matched=JOB["required_skills"], missing=[], fit={})
    t = template_explanation(p2)
    assert t.gaps == [] and t.confidence == "high" and verify_explanation(t, p2).ok


def test_pack_exposes_only_known_ids(pack):
    ids = pack_ids(pack)
    assert "c.skill.1" in ids and "j.req.4" in ids and "f.counts" in ids and "c.skill.99" not in ids


@pytest.mark.parametrize("mode,reason", [("timeout", "timeout"), ("rate_limit", "rate_limit"), ("malformed", "malformed"),
                                          ("bad_ids", "unverified"), ("invented_skill", "unverified")])
def test_every_llm_failure_mode_falls_back_to_a_verified_template(pack, mode, reason):
    out = generate_explanation(pack, FakeLLMClient(mode), "m")
    assert out.source == "template" and out.fallback_reason == reason
    assert verify_explanation(out.explanation, pack).ok
    assert out.calls and out.calls[0].status != "ok"


def test_happy_path_returns_llm_explanation_with_cacheable_record(pack):
    out = generate_explanation(pack, FakeLLMClient(), "m")
    assert out.source == "llm" and out.grounding_score == 1.0
    rec = out.calls[-1]
    assert rec.status == "ok" and rec.cache_key and rec.response_json
    hit = explain_from_cache(pack, "m", rec.response_json)
    assert hit and hit.source == "cache"


def test_malformed_then_valid_uses_one_retry(pack):
    class Flaky(FakeLLMClient):
        n = 0

        def complete_json(self, **kw):
            Flaky.n += 1
            self.mode = "malformed" if Flaky.n == 1 else "ok"
            return super().complete_json(**kw)

    c = Flaky()
    out = generate_explanation(pack, c, "m")
    assert out.source == "llm" and Flaky.n == 2
    assert [x.status for x in out.calls] == ["invalid", "ok"]


def test_corrupt_or_stale_cache_entry_is_treated_as_miss(pack):
    assert explain_from_cache(pack, "m", {"summary": "x"}) is None
    stale = good().model_dump()
    stale["strengths"][0]["text"] = "You use kubernetes."
    assert explain_from_cache(pack, "m", stale) is None


def test_prompt_contains_only_pack_data(pack):
    seen = {}

    class Spy(FakeLLMClient):
        def complete_json(self, **kw):
            seen["user"] = kw["user"]
            return super().complete_json(**kw)

    generate_explanation(pack, Spy(), "m")
    payload = json.loads(seen["user"])
    assert set(payload) == {"evidence_pack"}


def test_skill_words_in_the_job_title_are_allowed():
    job = {**JOB, "title": "Machine Learning Engineer"}
    p = build_evidence_pack(cand_skills=["python"], cand_years=1, preferred_roles=[], job=job, matched=["python"],
                            missing=["docker", "aws"], fit={})
    e = ExplanationModel(summary="Matched 1 of 4 required skills for Machine Learning Engineer.",
                         strengths=[Claim(text="You already use python.", evidence_ids=["c.skill.1", "j.req.1"])])
    assert verify_explanation(e, p).ok
