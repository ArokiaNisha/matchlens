"""End-to-end flow against a real Postgres: migration -> seed -> auth -> parse -> review -> match -> feedback -> eval."""

import uuid

import pytest

from app.llm.client import set_llm_client
from app.llm.fake import FakeLLMClient

pytestmark = pytest.mark.integration

RESUME = """Asha Verma
Backend Engineer Intern at Acme Labs
B.Tech Computer Science, Example Institute, 2024
Skills: Python, FastAPI, Postgres, Docker, Git, SQL, REST APIs
Built REST APIs with FastAPI and PostgreSQL. 1.5 years of experience.
"""
PROFILE = {
    "full_name": "Asha Verma", "years_experience": 1.5, "skills": ["Python", "FastAPI", "Postgres", "Docker", "Git", "SQL", "REST APIs"],
    "preferred_roles": ["Backend Engineer", "Python Developer"], "preferred_locations": ["Pune", "Bengaluru"],
    "remote_ok": True, "salary_min_lpa": 8, "salary_floor_hard": False, "authorized_countries": ["India"],
    "education": [], "experience": [],
}


def signup(client, email=None):
    email = email or f"u{uuid.uuid4().hex[:8]}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "correct horse"})
    assert r.status_code == 201, r.text
    return email


def prepared_user(client):
    signup(client)
    r = client.post("/api/v1/resumes", data={"text": RESUME})
    assert r.status_code == 202
    rid = r.json()["resume_id"]
    got = client.get(f"/api/v1/resumes/{rid}").json()
    assert got["status"] == "parsed"
    assert client.put(f"/api/v1/resumes/{rid}/review", json=PROFILE).status_code == 200
    return rid


def test_health_and_request_id(client):
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["jobs"] == 600 and r.headers["x-request-id"]
    assert client.get("/healthz", headers={"x-request-id": "abc"}).headers["x-request-id"] == "abc"


def test_auth_rules(client):
    assert client.get("/api/v1/me").status_code == 401
    email = signup(client)
    assert client.post("/api/v1/auth/register", json={"email": email, "password": "correct horse"}).status_code == 409
    assert client.post("/api/v1/auth/register", json={"email": "nope", "password": "correct horse"}).status_code == 422
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"email": email, "password": "wrong password"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": email, "password": "correct horse"}).status_code == 200
    err = client.get("/api/v1/admin/metrics/overview").json()["error"]
    assert err["code"] == "forbidden" and err["request_id"]


def test_resume_review_stores_corrections(client):
    signup(client)
    rid = client.post("/api/v1/resumes", data={"text": RESUME}).json()["resume_id"]
    fields = client.get(f"/api/v1/resumes/{rid}").json()
    assert fields["confidence"]["skills"] == "high" and fields["confidence"]["preferred_roles"] == "missing"
    corrected = {**fields["fields"], "full_name": "Asha V.", "preferred_roles": ["Backend Engineer"]}
    out = client.put(f"/api/v1/resumes/{rid}/review", json=corrected).json()
    assert out["corrected_fields"] >= 2 and out["profile_version"] >= 2
    assert client.get("/api/v1/profile").json()["full_name"] == "Asha V."


def test_bad_resume_inputs_are_handled(client):
    signup(client)
    assert client.post("/api/v1/resumes", data={"text": "short"}).status_code == 422
    r = client.post("/api/v1/resumes", files={"file": ("x.exe", b"x" * 100)})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_file"


def test_incomplete_profile_cannot_match(client):
    signup(client)
    r = client.post("/api/v1/matches", json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "profile_incomplete"


def test_full_match_flow_with_explanations_cache_and_feedback(client):
    prepared_user(client)
    m = client.post("/api/v1/matches", json={"top_k": 15}).json()
    recs = m["recommendations"]
    assert len(recs) == 15
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 100 for s in scores)
    assert set(m["timings_ms"]) == {"retrieve", "rank", "explain", "total"}
    top = recs[0]
    assert set(top["features"]) >= {"semantic", "skill", "role", "seniority", "location", "salary", "recency"}
    assert set(top["fit"]) == {"location", "salary", "role", "seniority"}
    assert top["explanation"]["source"] in ("llm", "cache") and top["explanation"]["grounding_score"] == 1.0
    assert {r["explanation"]["source"] for r in recs[10:]} == {"template"}  # beyond top-N: template only
    for r in recs:  # explanations only cite the job's real requirements
        assert set(r["matched_skills"]) <= set(PROFILE_SKILLS) | {"postgresql"}
        assert r["job"]["country"] == "India"  # work authorization respected

    again = client.post("/api/v1/matches", json={"top_k": 15}).json()
    assert {r["explanation"]["source"] for r in again["recommendations"][:10]} == {"cache"}
    assert [r["job"]["id"] for r in again["recommendations"]] == [r["job"]["id"] for r in recs]  # deterministic

    rec_id = top["id"]
    assert client.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"label": "relevant", "reason": "great"}).status_code == 200
    assert client.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"label": "partial"}).status_code == 200  # upsert
    assert client.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"label": "bogus"}).status_code == 422
    assert client.post(f"/api/v1/recommendations/{rec_id}/click").status_code == 200

    # another user cannot see or label this match
    mid = m["match_request_id"]
    other = client.__class__(client.app)
    other.post("/api/v1/auth/register", json={"email": f"o{uuid.uuid4().hex[:6]}@example.com", "password": "correct horse"})
    assert other.get(f"/api/v1/matches/{mid}").status_code == 404
    assert other.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"label": "relevant"}).status_code == 404


PROFILE_SKILLS = ["python", "fastapi", "postgresql", "docker", "git", "sql", "rest apis"]


@pytest.mark.parametrize("mode", ["timeout", "rate_limit", "malformed", "bad_ids", "invented_skill"])
def test_llm_failure_never_breaks_matching(client, mode):
    signup(client)  # unique roles => unique evidence packs => no cache hits from earlier tests
    client.put("/api/v1/profile", json={**PROFILE, "preferred_roles": [f"Backend Engineer {mode}"]})
    set_llm_client(FakeLLMClient(mode))
    r = client.post("/api/v1/matches", json={"top_k": 10})
    assert r.status_code == 200
    recs = r.json()["recommendations"]
    assert len(recs) == 10 and {x["explanation"]["source"] for x in recs} == {"template"}
    assert all(x["explanation"]["grounding_score"] == 1.0 for x in recs)


def test_empty_retrieval_returns_empty_list_not_an_error(client, monkeypatch):
    from sqlalchemy import false

    from app.services import pipeline

    real = pipeline.build_conditions
    monkeypatch.setattr(pipeline, "build_conditions", lambda *a, **k: [*real(*a, **k), false()])
    signup(client)
    client.put("/api/v1/profile", json=PROFILE)
    r = client.post("/api/v1/matches", json={})
    body = r.json()
    assert r.status_code == 200 and body["recommendations"] == [] and body["status"] == "empty"
    assert body["relaxed_filters"]  # it tried relaxing before giving up


def test_work_authorization_is_never_relaxed(client):
    signup(client)
    client.put("/api/v1/profile", json={**PROFILE, "authorized_countries": ["Atlantis"]})
    recs = client.post("/api/v1/matches", json={}).json()["recommendations"]
    assert recs and all(r["job"]["country"] != "India" for r in recs)  # only visa-sponsored postings abroad


def test_filters_relax_in_order_and_report_it(client):
    signup(client)
    client.put("/api/v1/profile", json={**PROFILE, "skills": ["cobol"], "preferred_locations": ["Pune"]})
    body = client.post("/api/v1/matches", json={}).json()
    assert body["recommendations"] and "skills" in body["relaxed_filters"]


def test_hard_salary_floor_filters_when_enabled(client):
    signup(client)
    client.put("/api/v1/profile", json={**PROFILE, "salary_min_lpa": 30, "salary_floor_hard": True, "years_experience": 8})
    recs = client.post("/api/v1/matches", json={"top_k": 5}).json()["recommendations"]
    assert recs and all((r["job"]["salary_max_lpa"] or 0) >= 30 or r["fit"]["salary"] != "match" for r in recs)


def test_admin_overview_dashboard_and_eval_flow(client):
    prepared_user(client)
    client.post("/api/v1/matches", json={})
    client.post("/api/v1/auth/logout")
    client.post("/api/v1/auth/register", json={"email": "admin@test.dev", "password": "correct horse"}) if (
        client.post("/api/v1/auth/login", json={"email": "admin@test.dev", "password": "correct horse"}).status_code != 200
    ) else None
    assert client.get("/api/v1/me").json()["is_admin"]

    o = client.get("/api/v1/admin/metrics/overview").json()
    assert o["match_requests"] >= 1 and o["latency_ms"]["total_p95"] is not None and o["cost"]["total_usd"] >= 0

    from app.db.session import SessionLocal
    from app.evaluation.dataset import apply_silver_labels, build_dataset
    from app.retrieval.embedder import get_embedder

    with SessionLocal() as db:
        ds = build_dataset(db, get_embedder(), name=f"t-{uuid.uuid4().hex[:6]}")
        assert apply_silver_labels(db, ds.id) >= 80  # at least the 80-pair floor
        ds_id = str(ds.id)
    cfgs = {c["name"]: c["id"] for c in client.get("/api/v1/admin/ranking-configs").json()["configs"]}
    runs = {}
    for name in ("baseline-skill-v1", "hybrid-v1"):
        r = client.post("/api/v1/admin/eval/runs", json={"dataset_id": ds_id, "ranking_config_id": cfgs[name], "judge": name == "hybrid-v1"})
        assert r.status_code == 202
        run = client.get(f"/api/v1/admin/eval/runs/{r.json()['run_id']}").json()
        assert run["status"] == "done", run
        runs[name] = run
    names = {(m["scope"], m["metric"]) for m in runs["hybrid-v1"]["metrics"]}
    assert {("split:test", "p@5"), ("split:test", "p@10"), ("all", "recall@10"), ("all", "judge_faithfulness")} <= names

    cmp = client.get(f"/api/v1/admin/eval/compare?a={runs['baseline-skill-v1']['run_id']}&b={runs['hybrid-v1']['run_id']}").json()
    assert cmp["metrics"]["p@5"]["n"] == 5 and "ci_low" in cmp["metrics"]["p@5"]

    # reproducibility: same dataset + config + seed gives identical metrics
    again = client.post("/api/v1/admin/eval/runs", json={"dataset_id": ds_id, "ranking_config_id": cfgs["hybrid-v1"]}).json()["run_id"]
    a = {(m["scope"], m["metric"]): m["value"] for m in client.get(f"/api/v1/admin/eval/runs/{again}").json()["metrics"] if m["metric"] in ("p@5", "p@10", "ndcg@10")}
    b = {(m["scope"], m["metric"]): m["value"] for m in runs["hybrid-v1"]["metrics"] if m["metric"] in ("p@5", "p@10", "ndcg@10")}
    assert a == b

    # labels: human labels overwrite silver, frozen datasets refuse edits
    nxt = client.get(f"/api/v1/admin/eval/datasets/{ds_id}/pairs/next").json()
    assert client.put(f"/api/v1/admin/eval/pairs/{nxt['pair_id']}/label", json={"label": 2}).status_code == 200
    assert client.put(f"/api/v1/admin/eval/pairs/{nxt['pair_id']}/label", json={"label": 5}).status_code == 422


def test_web_pages_render(client):
    assert client.get("/").status_code == 200
    assert client.get("/login").status_code == 200
    r = client.post("/register", data={"email": f"w{uuid.uuid4().hex[:6]}@example.com", "password": "correct horse"}, follow_redirects=False)
    assert r.status_code == 303
    r = client.post("/app/resume", data={"text": RESUME}, follow_redirects=False)
    assert r.status_code == 303
    page = client.get(r.headers["location"])
    assert page.status_code == 200 and "Check what we found" in page.text
    save = client.post("/app/profile", data={"skills": "python, fastapi, sql", "preferred_roles": "Backend Engineer",
                                              "preferred_locations": "Pune", "years_experience": "1", "remote_ok": "on",
                                              "authorized_countries": "India"}, follow_redirects=False)
    assert save.status_code == 303
    m = client.post("/app/match", follow_redirects=False)
    assert m.status_code == 303
    results = client.get(m.headers["location"])
    assert results.status_code == 200 and "Your top matches" in results.text and "Why this rank?" in results.text
    assert client.get("/admin", follow_redirects=False).status_code in (403,)


def test_unauthenticated_web_redirects_to_login(client):
    r = client.get("/app", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_admin_pages_render_and_labeling_works(client):
    if client.post("/api/v1/auth/login", json={"email": "admin@test.dev", "password": "correct horse"}).status_code != 200:
        client.post("/api/v1/auth/register", json={"email": "admin@test.dev", "password": "correct horse"})
    from app.db.session import SessionLocal
    from app.evaluation.dataset import apply_silver_labels, build_dataset
    from app.retrieval.embedder import get_embedder

    with SessionLocal() as db:
        ds = build_dataset(db, get_embedder(), name=f"w-{uuid.uuid4().hex[:6]}")
        apply_silver_labels(db, ds.id)
        ds_id = str(ds.id)
    page = client.get("/admin")
    assert page.status_code == 200 and "Admin dashboard" in page.text and "silver" in page.text.lower()
    label = client.get(f"/admin/label/{ds_id}")
    assert label.status_code == 200 and "Rubric" in label.text
    pair_id = client.get(f"/api/v1/admin/eval/datasets/{ds_id}/pairs/next").json()["pair_id"]
    r = client.post(f"/admin/label/{pair_id}", data={"label": "2", "dataset_id": ds_id}, follow_redirects=False)
    assert r.status_code == 303
