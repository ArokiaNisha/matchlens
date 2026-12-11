"""JSON API under /api/v1. Thin: validation and auth here, behaviour in app/services."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Request, UploadFile
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.api.deps import current_profile, current_user, request_id, require_admin
from app.config import settings
from app.db.models import (
    CandidateProfile,
    EvaluationDataset,
    EvaluationPair,
    EvaluationRun,
    Job,
    MatchRequest,
    RankingConfig,
    Recommendation,
    RecommendationFeedback,
    Resume,
    User,
)
from app.db.session import SessionLocal, get_db
from app.errors import AppError
from app.evaluation.judge import judge_explanation
from app.evaluation.runner import compare_runs, run_eval, run_metrics, start_run
from app.explanation.evidence import build_evidence_pack
from app.llm.client import get_llm_client
from app.parsing.text_extract import UnsupportedFile, extract_text
from app.ranking.scorer import DEFAULT_PARAMS
from app.retrieval.embedder import get_embedder
from app.schemas import (
    EvalRunIn,
    FeedbackIn,
    LabelIn,
    LoginIn,
    MatchIn,
    ProfileIn,
    ProfileOut,
    RankingConfigIn,
    RegisterIn,
)
from app.services import auth as auth_svc
from app.services import resume as resume_svc
from app.services import stats
from app.services.llm_log import persist_calls
from app.services.match import run_match, serialize_match
from app.services.profile import apply_profile, profile_to_in, profile_view

router = APIRouter(prefix="/api/v1")
health = APIRouter()


@health.get("/healthz")
def healthz():
    return {"status": "ok"}


@health.get("/readyz")
def readyz(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    n_jobs = db.scalar(select(func.count()).select_from(Job))
    return {"status": "ready", "jobs": n_jobs}


# ---- auth ---------------------------------------------------------------------------------
@router.post("/auth/register", status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    user = auth_svc.register(db, body.email, body.password)
    request.session["uid"] = str(user.id)
    return {"id": str(user.id), "email": user.email, "is_admin": user.is_admin}


@router.post("/auth/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    user = auth_svc.authenticate(db, body.email, body.password)
    request.session["uid"] = str(user.id)
    return {"id": str(user.id), "email": user.email, "is_admin": user.is_admin}


@router.post("/auth/logout")
def logout(request: Request):
    request.session.clear()
    return {"ok": True}


@router.get("/me")
def me(user: User = Depends(current_user)):
    return {"id": str(user.id), "email": user.email, "is_admin": user.is_admin}


# ---- profile ------------------------------------------------------------------------------
@router.get("/profile", response_model=ProfileOut)
def get_profile_(p: CandidateProfile = Depends(current_profile)):
    return ProfileOut(**profile_to_in(p).model_dump(), version=p.version)


@router.put("/profile", response_model=ProfileOut)
def put_profile(body: ProfileIn, p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    apply_profile(db, p, body)
    return ProfileOut(**profile_to_in(p).model_dump(), version=p.version)


# ---- resumes ------------------------------------------------------------------------------
@router.post("/resumes", status_code=202)
async def upload_resume(
    bg: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    text_body: str | None = Form(default=None, alias="text"),
    p: CandidateProfile = Depends(current_profile),
    db: Session = Depends(get_db),
):
    if file is not None and file.filename:
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise AppError(413, "file_too_large", "Max upload size is 5 MB.")
        try:
            raw = extract_text(file.filename, data)
        except UnsupportedFile as e:
            raise AppError(422, "unreadable_file", str(e)) from e
        name = file.filename
    elif text_body and len(text_body.strip()) >= 30:
        raw, name = text_body.strip()[:20_000], None
    else:
        raise AppError(422, "empty_resume", "Upload a file or paste at least a few lines of resume text.")
    r = resume_svc.create_resume(db, p, name, raw)
    bg.add_task(resume_svc.run_parse, r.id, request_id())
    return {"resume_id": str(r.id), "status": r.status}


def _own_resume(db: Session, p: CandidateProfile, resume_id: uuid.UUID) -> Resume:
    r = db.get(Resume, resume_id)
    if r is None or r.profile_id != p.id:
        raise AppError(404, "not_found", "Resume not found.")
    return r


@router.get("/resumes/{resume_id}")
def get_resume(resume_id: uuid.UUID, p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    r = _own_resume(db, p, resume_id)
    out = {"resume_id": str(r.id), "status": r.status, "parser": r.parser, "note": r.error}
    if r.status in ("parsed", "reviewed"):
        data, conf = resume_svc.extracted_as_profile(db, r)
        out |= {"fields": data.model_dump(), "confidence": conf}
    return out


@router.put("/resumes/{resume_id}/review")
def review_resume(
    resume_id: uuid.UUID, body: ProfileIn, p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)
):
    r = _own_resume(db, p, resume_id)
    if r.status not in ("parsed", "reviewed"):
        raise AppError(409, "not_parsed", "This resume has not finished parsing.")
    corrected = resume_svc.apply_review(db, r, p, body)
    return {"status": "reviewed", "corrected_fields": corrected, "profile_version": p.version}


# ---- jobs ---------------------------------------------------------------------------------
def _job_dict(j: Job) -> dict:
    return {
        "id": str(j.id), "title": j.title, "company": j.company, "city": j.city, "country": j.country,
        "remote_type": j.remote_type, "required_skills": j.required_skills, "nice_skills": j.nice_skills,
        "min_years": j.min_years, "max_years": j.max_years, "salary_min_lpa": j.salary_min_lpa,
        "salary_max_lpa": j.salary_max_lpa, "posted_at": j.posted_at.isoformat(), "description": j.description,
    }


@router.get("/jobs")
def list_jobs(q: str | None = None, city: str | None = None, limit: int = 20, offset: int = 0,
              _: User = Depends(current_user), db: Session = Depends(get_db)):
    stmt = select(Job).order_by(Job.posted_at.desc(), Job.source_id).limit(min(limit, 50)).offset(offset)
    if q:
        stmt = stmt.where(Job.tsv.op("@@")(func.websearch_to_tsquery("english", q)))
    if city:
        stmt = stmt.where(Job.city == city)
    return {"jobs": [_job_dict(j) for j in db.scalars(stmt)]}


@router.get("/jobs/{job_id}")
def get_job(job_id: uuid.UUID, _: User = Depends(current_user), db: Session = Depends(get_db)):
    j = db.get(Job, job_id)
    if j is None:
        raise AppError(404, "not_found", "Job not found.")
    return _job_dict(j)


# ---- matches ------------------------------------------------------------------------------
@router.post("/matches")
def create_match(body: MatchIn, p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    mr = run_match(db, p, body.top_k, body.ranking_config_id, body.remote_only, request_id())
    return serialize_match(db, mr)


@router.get("/matches")
def list_matches(p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    rows = db.scalars(select(MatchRequest).where(MatchRequest.profile_id == p.id).order_by(MatchRequest.created_at.desc()).limit(20))
    return {"matches": [{"id": str(m.id), "created_at": m.created_at.isoformat(), "candidates": m.candidate_count, "total_ms": m.total_ms} for m in rows]}


@router.get("/matches/{match_id}")
def get_match(match_id: uuid.UUID, p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    mr = db.get(MatchRequest, match_id)
    if mr is None or mr.profile_id != p.id:
        raise AppError(404, "not_found", "Match not found.")
    return serialize_match(db, mr)


# ---- feedback -----------------------------------------------------------------------------
def _own_rec(db: Session, user: User, rec_id: uuid.UUID) -> Recommendation:
    rec = db.get(Recommendation, rec_id)
    if rec is None:
        raise AppError(404, "not_found", "Recommendation not found.")
    mr = db.get(MatchRequest, rec.match_request_id)
    prof = db.get(CandidateProfile, mr.profile_id)
    if prof.user_id != user.id:
        raise AppError(404, "not_found", "Recommendation not found.")
    return rec


def _fb_row(db: Session, rec: Recommendation, user: User) -> RecommendationFeedback:
    row = db.scalar(select(RecommendationFeedback).where(
        RecommendationFeedback.recommendation_id == rec.id, RecommendationFeedback.user_id == user.id))
    if row is None:
        row = RecommendationFeedback(recommendation_id=rec.id, user_id=user.id)
        db.add(row)
    return row


def save_feedback(db: Session, user: User, rec_id: uuid.UUID, body: FeedbackIn) -> RecommendationFeedback:
    rec = _own_rec(db, user, rec_id)
    row = _fb_row(db, rec, user)
    row.label, row.reason = body.label, body.reason
    db.commit()
    return row


@router.post("/recommendations/{rec_id}/feedback")
def post_feedback(rec_id: uuid.UUID, body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = save_feedback(db, user, rec_id, body)
    return {"recommendation_id": str(rec_id), "label": row.label}


@router.post("/recommendations/{rec_id}/click")
def post_click(rec_id: uuid.UUID, user: User = Depends(current_user), db: Session = Depends(get_db)):
    rec = _own_rec(db, user, rec_id)
    row = _fb_row(db, rec, user)
    row.clicked_at = row.clicked_at or datetime.now(UTC)
    db.commit()
    return {"ok": True}


# ---- admin --------------------------------------------------------------------------------
admin = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@admin.get("/metrics/overview")
def metrics_overview(db: Session = Depends(get_db)):
    return stats.overview(db)


@admin.get("/ranking-configs")
def list_configs(db: Session = Depends(get_db)):
    return {"configs": [
        {"id": str(c.id), "name": c.name, "version": c.version, "weights": c.weights, "params": c.params, "is_default": c.is_default}
        for c in db.scalars(select(RankingConfig).order_by(RankingConfig.created_at))
    ]}


@admin.post("/ranking-configs", status_code=201)
def create_config(body: RankingConfigIn, db: Session = Depends(get_db)):
    """Configs are immutable: a change is a new row (new name), so past runs stay reproducible."""
    if db.scalar(select(RankingConfig).where(RankingConfig.name == body.name)):
        raise AppError(409, "config_exists", "Config names are immutable; choose a new name.")
    row = RankingConfig(name=body.name, version=1, weights=body.weights, params=body.params or DEFAULT_PARAMS)
    db.add(row)
    db.commit()
    return {"id": str(row.id), "name": row.name}


@admin.get("/eval/datasets")
def list_datasets(db: Session = Depends(get_db)):
    out = []
    for d in db.scalars(select(EvaluationDataset).order_by(EvaluationDataset.created_at.desc())):
        total = db.scalar(select(func.count()).select_from(EvaluationPair).where(EvaluationPair.dataset_id == d.id))
        labeled = db.scalar(select(func.count()).select_from(EvaluationPair).where(EvaluationPair.dataset_id == d.id, EvaluationPair.label.is_not(None)))
        out.append({"id": str(d.id), "name": d.name, "version": d.version, "frozen": d.frozen, "pairs": total, "labeled": labeled})
    return {"datasets": out}


def next_unlabeled(db: Session, dataset_id: uuid.UUID, admin_email: str) -> dict | None:
    pair = db.scalar(
        select(EvaluationPair)
        .where(EvaluationPair.dataset_id == dataset_id, (EvaluationPair.label.is_(None)) | (EvaluationPair.labeler == "silver-heuristic"))
        .order_by(EvaluationPair.persona_key, EvaluationPair.id).limit(1)
    )
    if pair is None:
        return None
    job = db.get(Job, pair.job_id)
    return {"pair_id": str(pair.id), "persona_key": pair.persona_key, "candidate": pair.candidate_snapshot, "job": _job_dict(job)}


@admin.get("/eval/datasets/{dataset_id}/pairs/next")
def api_next_pair(dataset_id: uuid.UUID, user: User = Depends(require_admin), db: Session = Depends(get_db)):
    return next_unlabeled(db, dataset_id, user.email) or {"done": True}


def save_label(db: Session, pair_id: uuid.UUID, label: int, email: str) -> None:
    pair = db.get(EvaluationPair, pair_id)
    if pair is None:
        raise AppError(404, "not_found", "Pair not found.")
    ds = db.get(EvaluationDataset, pair.dataset_id)
    if ds.frozen:
        raise AppError(409, "dataset_frozen", "This dataset is frozen; create a new version to relabel.")
    pair.label, pair.labeler = label, f"human:{email}"
    db.commit()


@admin.put("/eval/pairs/{pair_id}/label")
def api_label(pair_id: uuid.UUID, body: LabelIn, user: User = Depends(require_admin), db: Session = Depends(get_db)):
    save_label(db, pair_id, body.label, user.email)
    return {"ok": True}


def _run_eval_task(run_id: uuid.UUID, judge: bool) -> None:
    db = SessionLocal()
    try:
        run = db.get(EvaluationRun, run_id)
        run_eval(db, run, get_embedder(), get_llm_client(), judge)
    finally:
        db.close()


@admin.post("/eval/runs", status_code=202)
def create_run(body: EvalRunIn, bg: BackgroundTasks, db: Session = Depends(get_db)):
    if db.get(EvaluationDataset, body.dataset_id) is None or db.get(RankingConfig, body.ranking_config_id) is None:
        raise AppError(404, "not_found", "Dataset or config not found.")
    run = start_run(db, body.dataset_id, body.ranking_config_id, judge=body.judge)
    bg.add_task(_run_eval_task, run.id, body.judge)
    return {"run_id": str(run.id), "status": run.status}


@admin.get("/eval/runs/{run_id}")
def get_run(run_id: uuid.UUID, db: Session = Depends(get_db)):
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise AppError(404, "not_found", "Run not found.")
    m = run_metrics(db, run.id)
    return {
        "run_id": str(run.id), "status": run.status, "error": run.error, "git_sha": run.git_sha, "seed": run.seed,
        "metrics": [
            {"scope": s, "metric": n, "value": round(v.value, 4), "ci_low": v.ci_low, "ci_high": v.ci_high}
            for (s, n), v in sorted(m.items()) if not s.startswith("persona:")
        ],
    }


@admin.get("/eval/compare")
def api_compare(a: uuid.UUID, b: uuid.UUID, scope: str = "split:test", db: Session = Depends(get_db)):
    ra, rb = db.get(EvaluationRun, a), db.get(EvaluationRun, b)
    if ra is None or rb is None or ra.dataset_id != rb.dataset_id:
        raise AppError(422, "incomparable", "Runs must exist and use the same dataset.")
    return {"scope": scope, "a": str(a), "b": str(b), "metrics": compare_runs(db, ra, rb, scope)}


@admin.post("/judge/sample")
def judge_sample(n: int = 20, db: Session = Depends(get_db)):
    """Judge recent explanations that have no rating yet (LLM-as-judge; human labels remain truth)."""
    llm = get_llm_client()
    recs = db.scalars(select(Recommendation).where(Recommendation.judge_scores.is_(None), Recommendation.explanation_source != "template")
                      .order_by(Recommendation.id).limit(min(n, 50))).all()
    judged = 0
    for rec in recs:
        mr = db.get(MatchRequest, rec.match_request_id)
        prof = db.get(CandidateProfile, mr.profile_id)
        job = db.get(Job, rec.job_id)
        cand = profile_view(prof)
        pack = build_evidence_pack(cand_skills=cand.skills, cand_years=cand.years, preferred_roles=cand.preferred_roles,
                                   job={"title": job.title, "company": job.company, "required_skills": list(job.required_skills),
                                        "nice_skills": list(job.nice_skills), "min_years": job.min_years, "max_years": job.max_years,
                                        "city": job.city, "remote_type": job.remote_type, "salary_min_lpa": job.salary_min_lpa,
                                        "salary_max_lpa": job.salary_max_lpa},
                                   matched=rec.matched_skills, missing=rec.missing_skills, fit=rec.fit)
        scores, call = judge_explanation(llm, pack, {k: rec.explanation[k] for k in ("summary", "strengths", "gaps")})
        persist_calls(db, [call], request_id())
        if scores:
            rec.judge_scores = scores.model_dump()
            judged += 1
    db.commit()
    return {"judged": judged}


router.include_router(admin)
