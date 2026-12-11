"""Server-rendered UI (Jinja2 + HTMX). Calls the same services as the JSON API."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api import routes as api
from app.api.deps import current_profile, current_user, request_id, require_admin
from app.config import settings
from app.db.models import (
    CandidateProfile,
    EvaluationDataset,
    EvaluationRun,
    Job,
    MatchRequest,
    RankingConfig,
    Resume,
    User,
)
from app.db.session import get_db
from app.errors import AppError
from app.evaluation.runner import compare_runs, run_metrics, start_run
from app.parsing.text_extract import UnsupportedFile, extract_text
from app.schemas import FeedbackIn, ProfileIn
from app.services import auth as auth_svc
from app.services import resume as resume_svc
from app.services import stats
from app.services.match import run_match, serialize_match
from app.services.profile import (
    apply_profile,
    education_from_lines,
    education_to_lines,
    experience_from_lines,
    experience_to_lines,
    profile_to_in,
    split_csv,
)

web = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
templates.env.globals["usd_inr"] = settings.usd_inr


def render(request: Request, name: str, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(request, name, {"user": ctx.pop("user", None), **ctx})


def _optional_user(request: Request, db: Session) -> User | None:
    uid = request.session.get("uid")
    try:
        return db.get(User, uuid.UUID(uid)) if uid else None
    except ValueError:
        return None


@web.get("/", response_class=HTMLResponse)
def landing(request: Request, db: Session = Depends(get_db)):
    user = _optional_user(request, db)
    if user:
        return RedirectResponse("/app", status_code=303)
    return render(request, "landing.html")


@web.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return render(request, "auth.html", mode="register")


@web.post("/register")
def register_submit(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    try:
        user = auth_svc.register(db, email, password)
    except AppError as e:
        return render(request, "auth.html", mode="register", error=e.message, email=email)
    request.session["uid"] = str(user.id)
    return RedirectResponse("/app", status_code=303)


@web.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return render(request, "auth.html", mode="login")


@web.post("/login")
def login_submit(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    try:
        user = auth_svc.authenticate(db, email, password)
    except AppError as e:
        return render(request, "auth.html", mode="login", error=e.message, email=email)
    request.session["uid"] = str(user.id)
    return RedirectResponse("/app", status_code=303)


@web.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


# ---- candidate -----------------------------------------------------------------------------
def _profile_ctx(p: CandidateProfile, **extra) -> dict:
    d = profile_to_in(p)
    return {
        "p": d, "skills_csv": ", ".join(d.skills), "roles_csv": ", ".join(d.preferred_roles),
        "locs_csv": ", ".join(d.preferred_locations), "countries_csv": ", ".join(d.authorized_countries),
        "edu_lines": education_to_lines(d.education), "exp_lines": experience_to_lines(d.experience), **extra,
    }


def _profile_from_form(f) -> ProfileIn:
    def num(v):
        try:
            return float(v) if v not in (None, "") else None
        except ValueError:
            return None

    return ProfileIn(
        full_name=(f.get("full_name") or None), years_experience=num(f.get("years_experience")),
        education=education_from_lines(f.get("education") or ""), experience=experience_from_lines(f.get("experience") or ""),
        skills=split_csv(f.get("skills")), preferred_roles=split_csv(f.get("preferred_roles")),
        preferred_locations=split_csv(f.get("preferred_locations")), remote_ok=f.get("remote_ok") == "on",
        salary_min_lpa=num(f.get("salary_min_lpa")), salary_floor_hard=f.get("salary_floor_hard") == "on",
        authorized_countries=split_csv(f.get("authorized_countries")) or ["India"],
    )


@web.get("/app", response_class=HTMLResponse)
def app_home(request: Request, user: User = Depends(current_user), p: CandidateProfile = Depends(current_profile),
             db: Session = Depends(get_db)):
    resumes = db.scalars(select(Resume).where(Resume.profile_id == p.id).order_by(Resume.created_at.desc()).limit(3)).all()
    matches = db.scalars(select(MatchRequest).where(MatchRequest.profile_id == p.id).order_by(MatchRequest.created_at.desc()).limit(5)).all()
    return render(request, "app_home.html", user=user, resumes=resumes, matches=matches, **_profile_ctx(p, saved=request.query_params.get("saved")))


@web.post("/app/profile")
async def app_profile_save(request: Request, user: User = Depends(current_user), p: CandidateProfile = Depends(current_profile),
                           db: Session = Depends(get_db)):
    form = await request.form()
    apply_profile(db, p, _profile_from_form(form))
    return RedirectResponse("/app?saved=1", status_code=303)


@web.post("/app/resume")
async def app_resume_upload(request: Request, bg: BackgroundTasks, file: UploadFile | None = File(default=None),
                            text: str = Form(default=""), user: User = Depends(current_user),
                            p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    try:
        if file is not None and file.filename:
            data = await file.read(settings.max_upload_bytes + 1)
            if len(data) > settings.max_upload_bytes:
                raise AppError(413, "file_too_large", "Max upload size is 5 MB.")
            try:
                raw = extract_text(file.filename, data)
            except UnsupportedFile as e:
                raise AppError(422, "unreadable_file", str(e)) from e
            name = file.filename
        elif len(text.strip()) >= 30:
            raw, name = text.strip()[:20_000], None
        else:
            raise AppError(422, "empty_resume", "Upload a file or paste at least a few lines of resume text.")
    except AppError as e:
        return render(request, "app_home.html", user=user, resumes=[], matches=[], upload_error=e.message, **_profile_ctx(p))
    r = resume_svc.create_resume(db, p, name, raw)
    bg.add_task(resume_svc.run_parse, r.id, request_id())
    return RedirectResponse(f"/app/resume/{r.id}", status_code=303)


@web.get("/app/resume/{resume_id}", response_class=HTMLResponse)
def app_resume(request: Request, resume_id: uuid.UUID, user: User = Depends(current_user),
               p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    r = db.get(Resume, resume_id)
    if r is None or r.profile_id != p.id:
        raise AppError(404, "not_found", "Resume not found.")
    ctx: dict = {"r": r}
    if r.status in ("parsed", "reviewed"):
        data, conf = resume_svc.extracted_as_profile(db, r)
        tmp = CandidateProfile(**{k: v for k, v in data.model_dump().items()}, version=1)
        ctx |= _profile_ctx(tmp) | {"conf": conf}
    return render(request, "resume.html", user=user, **ctx)


@web.post("/app/resume/{resume_id}/review")
async def app_resume_review(request: Request, resume_id: uuid.UUID, user: User = Depends(current_user),
                            p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    r = db.get(Resume, resume_id)
    if r is None or r.profile_id != p.id:
        raise AppError(404, "not_found", "Resume not found.")
    form = await request.form()
    resume_svc.apply_review(db, r, p, _profile_from_form(form))
    return RedirectResponse("/app?saved=1", status_code=303)


@web.post("/app/match")
def app_match(request: Request, user: User = Depends(current_user), p: CandidateProfile = Depends(current_profile),
              db: Session = Depends(get_db), remote_only: str | None = Form(default=None)):
    try:
        mr = run_match(db, p, 15, None, remote_only == "on", request_id())
    except AppError as e:
        resumes = db.scalars(select(Resume).where(Resume.profile_id == p.id).limit(3)).all()
        return render(request, "app_home.html", user=user, resumes=resumes, matches=[], match_error=e.message, **_profile_ctx(p))
    return RedirectResponse(f"/app/matches/{mr.id}", status_code=303)


@web.get("/app/matches/{match_id}", response_class=HTMLResponse)
def app_match_view(request: Request, match_id: uuid.UUID, user: User = Depends(current_user),
                   p: CandidateProfile = Depends(current_profile), db: Session = Depends(get_db)):
    mr = db.get(MatchRequest, match_id)
    if mr is None or mr.profile_id != p.id:
        raise AppError(404, "not_found", "Match not found.")
    data = serialize_match(db, mr)
    from app.db.models import RecommendationFeedback

    fb = {str(f.recommendation_id): f for f in db.scalars(select(RecommendationFeedback).where(RecommendationFeedback.user_id == user.id))}
    return render(request, "matches.html", user=user, m=data, fb=fb)


@web.post("/app/rec/{rec_id}/feedback", response_class=HTMLResponse)
def app_feedback(request: Request, rec_id: uuid.UUID, label: str = Form(...), reason: str = Form(default=""),
                 user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = api.save_feedback(db, user, rec_id, FeedbackIn(label=label, reason=reason.strip() or None))  # type: ignore[arg-type]
    return render(request, "_feedback.html", rec_id=str(rec_id), row=row)


@web.get("/app/rec/{rec_id}/job", response_class=HTMLResponse)
def app_job(request: Request, rec_id: uuid.UUID, user: User = Depends(current_user), db: Session = Depends(get_db)):
    rec = api._own_rec(db, user, rec_id)
    api.post_click(rec_id, user, db)
    return render(request, "job.html", user=user, job=db.get(Job, rec.job_id), rec_id=str(rec_id))


# ---- admin ---------------------------------------------------------------------------------
def _metric_getter(m):
    return lambda scope, name: (m[(scope, name)].value if (scope, name) in m else None)


@web.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    configs = db.scalars(select(RankingConfig).order_by(RankingConfig.created_at)).all()
    datasets = api.list_datasets(db)["datasets"]
    runs = db.scalars(select(EvaluationRun).order_by(EvaluationRun.started_at.desc()).limit(10)).all()
    cfg_names = {c.id: c.name for c in configs}
    run_rows = []
    for r in runs:
        m = run_metrics(db, r.id)
        g = _metric_getter(m)
        run_rows.append({"run": r, "config": cfg_names.get(r.ranking_config_id), "p5_test": g("split:test", "p@5"),
                         "p10_test": g("split:test", "p@10"), "ndcg_test": g("split:test", "ndcg@10"),
                         "p5_dev": g("split:dev", "p@5"), "judge": g("all", "judge_faithfulness")})
    compare = None
    a, b = request.query_params.get("a"), request.query_params.get("b")
    if a and b:
        ra, rb = db.get(EvaluationRun, uuid.UUID(a)), db.get(EvaluationRun, uuid.UUID(b))
        if ra and rb and ra.dataset_id == rb.dataset_id:
            scope = request.query_params.get("scope", "split:test")
            compare = {"scope": scope, "a": cfg_names.get(ra.ranking_config_id), "b": cfg_names.get(rb.ranking_config_id),
                       "rows": compare_runs(db, ra, rb, scope)}
    return render(request, "admin.html", user=admin, o=stats.overview(db), configs=configs, datasets=datasets,
                  runs=run_rows, compare=compare, cfg_names=cfg_names)


@web.post("/admin/eval/run")
def admin_run(bg: BackgroundTasks, dataset_id: uuid.UUID = Form(...), config_id: uuid.UUID = Form(...),
              judge: str | None = Form(default=None), admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    run = start_run(db, dataset_id, config_id, judge=judge == "on")
    bg.add_task(api._run_eval_task, run.id, judge == "on")
    return RedirectResponse("/admin", status_code=303)


@web.post("/admin/judge")
def admin_judge(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    api.judge_sample(20, db)
    return RedirectResponse("/admin", status_code=303)


@web.get("/admin/label/{dataset_id}", response_class=HTMLResponse)
def admin_label(request: Request, dataset_id: uuid.UUID, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    ds = db.get(EvaluationDataset, dataset_id)
    nxt = api.next_unlabeled(db, dataset_id, admin.email)
    return render(request, "label.html", user=admin, ds=ds, nxt=nxt)


@web.post("/admin/label/{pair_id}")
def admin_label_save(pair_id: uuid.UUID, label: int = Form(...), dataset_id: uuid.UUID = Form(...),
                     admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    api.save_label(db, pair_id, label, admin.email)
    return RedirectResponse(f"/admin/label/{dataset_id}", status_code=303)
