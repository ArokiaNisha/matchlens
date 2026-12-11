from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.db.types import embedding_type


class Base(DeclarativeBase):
    pass


def _pk():
    return mapped_column(Uuid, primary_key=True, default=uuid.uuid4)


def _now():
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = _pk()
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = _now()


class CandidateProfile(Base):
    __tablename__ = "candidate_profiles"
    id: Mapped[uuid.UUID] = _pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    full_name: Mapped[str | None] = mapped_column(Text)
    years_experience: Mapped[float | None] = mapped_column(Float)
    education: Mapped[list] = mapped_column(JSONB, default=list)
    experience: Mapped[list] = mapped_column(JSONB, default=list)
    skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    preferred_roles: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    preferred_locations: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    remote_ok: Mapped[bool] = mapped_column(Boolean, default=True)
    salary_min_lpa: Mapped[float | None] = mapped_column(Float)
    salary_floor_hard: Mapped[bool] = mapped_column(Boolean, default=False)
    authorized_countries: Mapped[list[str]] = mapped_column(ARRAY(Text), default=lambda: ["India"])
    profile_text: Mapped[str | None] = mapped_column(Text)
    embedding = mapped_column(embedding_type(), nullable=True)
    embedding_hash: Mapped[str | None] = mapped_column(String(128))
    version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class LLMCall(Base):
    __tablename__ = "llm_calls"
    id: Mapped[uuid.UUID] = _pk()
    purpose: Mapped[str] = mapped_column(String(20), index=True)  # resume_parse | explain | judge
    model: Mapped[str] = mapped_column(String(80))
    prompt_version: Mapped[str] = mapped_column(String(20))
    cache_key: Mapped[str | None] = mapped_column(String(64))
    response_json: Mapped[dict | None] = mapped_column(JSONB)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(12))  # ok | invalid | timeout | rate_limit | error
    error: Mapped[str | None] = mapped_column(Text)
    request_id: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = _now()
    __table_args__ = (
        Index(
            "uq_llm_cache_ok",
            "cache_key",
            unique=True,
            postgresql_where=text("status = 'ok' AND cache_key IS NOT NULL"),
        ),
    )


class Resume(Base):
    __tablename__ = "resumes"
    id: Mapped[uuid.UUID] = _pk()
    profile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("candidate_profiles.id", ondelete="CASCADE"), index=True)
    filename: Mapped[str | None] = mapped_column(String(255))
    file_sha256: Mapped[str] = mapped_column(String(64))
    raw_text: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(12), default="uploaded")  # uploaded|parsing|parsed|failed|reviewed
    parser: Mapped[str | None] = mapped_column(String(20))  # llm | heuristic
    llm_call_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("llm_calls.id"))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()
    parsed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ExtractedProfileField(Base):
    __tablename__ = "extracted_profile_fields"
    id: Mapped[uuid.UUID] = _pk()
    resume_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"), index=True)
    field_path: Mapped[str] = mapped_column(String(40))
    llm_value: Mapped[dict | list | str | float | bool | None] = mapped_column(JSONB)
    llm_confidence: Mapped[str] = mapped_column(String(10), default="medium")  # high|medium|low|missing
    user_value: Mapped[dict | list | str | float | bool | None] = mapped_column(JSONB)
    was_corrected: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (UniqueConstraint("resume_id", "field_path", name="uq_field_per_resume"),)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[uuid.UUID] = _pk()
    source_id: Mapped[str] = mapped_column(String(40), unique=True)
    title: Mapped[str] = mapped_column(Text)
    company: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    required_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    nice_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    min_years: Mapped[float] = mapped_column(Float, default=0)
    max_years: Mapped[float] = mapped_column(Float, default=0)
    seniority: Mapped[str] = mapped_column(String(12))
    city: Mapped[str] = mapped_column(String(60))
    country: Mapped[str] = mapped_column(String(60), default="India")
    remote_type: Mapped[str] = mapped_column(String(10))  # onsite | hybrid | remote
    salary_min_lpa: Mapped[float | None] = mapped_column(Float)
    salary_max_lpa: Mapped[float | None] = mapped_column(Float)
    visa_sponsorship: Mapped[bool] = mapped_column(Boolean, default=False)
    posted_at: Mapped[date] = mapped_column(Date)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    # Generator ground truth. Used ONLY by the silver labeler, never by retrieval or ranking.
    meta: Mapped[dict] = mapped_column(JSONB, default=dict)
    search_text: Mapped[str] = mapped_column(Text, default="")
    tsv = mapped_column(TSVECTOR, Computed("to_tsvector('english'::regconfig, coalesce(search_text, ''))", persisted=True))
    __table_args__ = (
        Index("ix_jobs_tsv", "tsv", postgresql_using="gin"),
        Index("ix_jobs_required_skills", "required_skills", postgresql_using="gin"),
        Index("ix_jobs_city", "city"),
    )


class JobEmbedding(Base):
    __tablename__ = "job_embeddings"
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    model: Mapped[str] = mapped_column(String(80), primary_key=True)
    embedding = mapped_column(embedding_type())
    text_hash: Mapped[str] = mapped_column(String(64))


class RankingConfig(Base):
    __tablename__ = "ranking_configs"
    id: Mapped[uuid.UUID] = _pk()
    name: Mapped[str] = mapped_column(String(60), unique=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    weights: Mapped[dict] = mapped_column(JSONB)
    params: Mapped[dict] = mapped_column(JSONB)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = _now()


class MatchRequest(Base):
    __tablename__ = "match_requests"
    id: Mapped[uuid.UUID] = _pk()
    profile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("candidate_profiles.id", ondelete="CASCADE"), index=True)
    profile_version: Mapped[int] = mapped_column(Integer)
    ranking_config_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("ranking_configs.id"))
    filters: Mapped[dict] = mapped_column(JSONB, default=dict)
    relaxed_filters: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    candidate_count: Mapped[int] = mapped_column(Integer, default=0)
    retrieve_ms: Mapped[int] = mapped_column(Integer, default=0)
    rank_ms: Mapped[int] = mapped_column(Integer, default=0)
    explain_ms: Mapped[int] = mapped_column(Integer, default=0)
    total_ms: Mapped[int] = mapped_column(Integer, default=0)
    request_id: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(12), default="ok")
    created_at: Mapped[datetime] = _now()


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[uuid.UUID] = _pk()
    match_request_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("match_requests.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id"))
    rank: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(JSONB)
    matched_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    missing_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    fit: Mapped[dict] = mapped_column(JSONB)
    explanation: Mapped[dict] = mapped_column(JSONB)
    explanation_source: Mapped[str] = mapped_column(String(10))  # llm | cache | template
    grounding_score: Mapped[float] = mapped_column(Float, default=1.0)
    judge_scores: Mapped[dict | None] = mapped_column(JSONB)
    __table_args__ = (UniqueConstraint("match_request_id", "job_id", name="uq_rec_per_request"),)


class RecommendationFeedback(Base):
    __tablename__ = "recommendation_feedback"
    id: Mapped[uuid.UUID] = _pk()
    recommendation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("recommendations.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    label: Mapped[str | None] = mapped_column(String(12))  # relevant | partial | not_relevant
    reason: Mapped[str | None] = mapped_column(Text)
    clicked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _now()
    __table_args__ = (UniqueConstraint("recommendation_id", "user_id", name="uq_feedback_per_user"),)


class EvaluationDataset(Base):
    __tablename__ = "evaluation_datasets"
    id: Mapped[uuid.UUID] = _pk()
    name: Mapped[str] = mapped_column(String(80))
    version: Mapped[int] = mapped_column(Integer, default=1)
    split_config: Mapped[dict] = mapped_column(JSONB, default=dict)
    frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = _now()
    __table_args__ = (UniqueConstraint("name", "version", name="uq_dataset_version"),)


class EvaluationPair(Base):
    __tablename__ = "evaluation_pairs"
    id: Mapped[uuid.UUID] = _pk()
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_datasets.id", ondelete="CASCADE"), index=True)
    persona_key: Mapped[str] = mapped_column(String(40))
    split: Mapped[str] = mapped_column(String(5))  # dev | test
    candidate_snapshot: Mapped[dict] = mapped_column(JSONB)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id"))
    label: Mapped[int | None] = mapped_column(SmallInteger)  # 0 irrelevant, 1 partial, 2 relevant
    labeler: Mapped[str | None] = mapped_column(String(40))  # "human:<email>" or "silver-heuristic"
    second_label: Mapped[int | None] = mapped_column(SmallInteger)
    __table_args__ = (UniqueConstraint("dataset_id", "persona_key", "job_id", name="uq_pair"),)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id: Mapped[uuid.UUID] = _pk()
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_datasets.id"))
    ranking_config_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("ranking_configs.id"))
    git_sha: Mapped[str | None] = mapped_column(String(40))
    judge_model: Mapped[str | None] = mapped_column(String(80))
    seed: Mapped[int] = mapped_column(Integer, default=13)
    status: Mapped[str] = mapped_column(String(12), default="running")
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = _now()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvaluationMetric(Base):
    __tablename__ = "evaluation_metrics"
    id: Mapped[uuid.UUID] = _pk()
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True)
    metric: Mapped[str] = mapped_column(String(30))
    scope: Mapped[str] = mapped_column(String(50))  # all | split:dev | split:test | persona:<key>
    value: Mapped[float] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
