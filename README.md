# MatchLens

Job matching that shows its work. A candidate pastes a resume, reviews what was extracted, and gets ranked jobs. Each match lists matched and missing skills, a transparent score breakdown, and an explanation whose every claim is checked by code against the candidate's and job's actual data.

[![ci](https://github.com/ArokiaNisha/matchlens/actions/workflows/ci.yml/badge.svg)](https://github.com/ArokiaNisha/matchlens/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Run it locally:** `docker compose up --build`, then open http://localhost:8000 (see [Local setup](#local-setup)). **Jobs are synthetic.**

## Screenshots

| | |
|---|---|
| ![Landing](docs/screenshots/01-landing.png) | ![Resume review](docs/screenshots/02-resume-review.png) |
| ![Profile](docs/screenshots/03-profile.png) | ![Matches](docs/screenshots/04-matches.png) |

![Admin dashboard](docs/screenshots/05-admin.png)

Screenshots use the offline demo mode (fake LLM, hash embedder), so the cost and latency shown are not real-provider numbers.

## Problem

Job seekers get long lists with no reason to trust the order. MatchLens answers three questions per job: *why does this fit, what am I missing, and does the location and salary work?* It also measures how often it is right, using labeled data and real user feedback.

## What makes it different from "an LLM reads my resume"

1. **The LLM cannot invent facts.** Explanations come from an evidence pack with IDs. A deterministic verifier rejects unknown IDs, skills outside the pack, and numbers that are not in the pack. Fit labels (location, salary, role, seniority) are computed by code, not by the model. Failures fall back to a verified template, so a match is never blocked by the LLM.
2. **Ranking is transparent and versioned.** Weights live in immutable `ranking_configs` rows; each recommendation stores its feature breakdown.
3. **Evaluation is reproducible.** A frozen pooled dataset, a dev/test split, per-persona metrics, paired bootstrap confidence intervals, and `git_sha` + `seed` on every run.

## Architecture

```mermaid
flowchart LR
    U["Browser<br/>Jinja2 + HTMX"] --> API
    subgraph API["FastAPI app - one container"]
        R["api + web routers"]
        S["services"]
        RP["parsing"]
        RT["retrieval<br/>SQL filters + vector + keyword + RRF"]
        RK["ranking<br/>weighted features"]
        EX["explanation<br/>LLM + verifier + template"]
        EV["evaluation<br/>metrics + judge"]
        R --> S
        S --> RP
        S --> RT
        RT --> RK
        RK --> EX
        S --> EV
    end
    API --> DB[("PostgreSQL + pgvector")]
    RT --> EMB["Embedder<br/>fastembed bge-small"]
    RP --> LLM["LLMClient<br/>Groq, swappable"]
    EX --> LLM
    EV --> LLM
```

Request flow for `POST /api/v1/matches`: load profile and ranking config → embed profile (cached by hash) → SQL hard filters (work authorization, experience, location, salary floor, skill overlap) → vector top-N and full-text top-N → Reciprocal Rank Fusion → weighted rerank → top-10 LLM explanations in parallel under a 5 s budget (cache, retry once, template fallback) → persist everything.

## Retrieval trade-offs

| Approach | Good at | Bad at | Used for |
| --- | --- | --- | --- |
| Keyword (Postgres FTS) | Exact terms, acronyms, explainable | Paraphrase and synonyms | Baseline A, one leg of hybrid |
| Pure vector | Meaning and synonyms | Exact skills (Java vs JavaScript), constraints, uncalibrated scores | One leg of hybrid |
| Hybrid + filters + rerank (B) | Both, with constraints enforced in SQL | More tuning | Chosen |

Constraints are SQL predicates, not embeddings. If too few jobs survive, filters relax in a fixed order (salary → location → skills → experience) and the UI says what was relaxed. Work authorization is never relaxed. At 600 jobs the filtered vector query is an exact scan; the HNSW index is created by the migration for when the corpus grows.

## Tech stack

Python 3.11+, FastAPI, PostgreSQL 16 + pgvector, SQLAlchemy 2 + Alembic, Pydantic v2, fastembed (`bge-small-en-v1.5`, local ONNX), Groq via an OpenAI-compatible client (swappable), Jinja2 + HTMX + Tailwind, Docker Compose, GitHub Actions, pytest, ruff.

## Key features

- Resume parsing: PDF/DOCX/TXT/paste → LLM structured output (Pydantic-validated) → per-field confidence → user review. Corrections are stored per field (`extracted_profile_fields`) as future parsing eval data. Rule-based fallback if the LLM fails.
- Hybrid retrieval and configurable weighted ranking with a visible breakdown.
- Grounded explanations with a confidence/grounding indicator and a `llm | cache | template` source badge.
- Feedback (relevant / partial / not relevant + reason) and click logging.
- Admin dashboard: feedback relevance, explanation quality, p50/p95 latency per stage, cost per request and per recommendation, labeler mix, evaluation runs, and a before/after comparison with confidence intervals.
- Request IDs on every response and log line, JSON logs, one error shape.

## Evaluation

Protocol (details in [docs/EVALUATION.md](docs/EVALUATION.md)): 10 personas (5 dev, 5 test), pooled labeling of baseline-A top 10 ∪ hybrid-B top 10 ∪ 3 random jobs, labels 0/1/2, weights tuned on dev only, headline numbers on test only, paired bootstrap CIs.

**Results: not yet published.** The repository ships with SILVER labels (heuristic, derived from the generator's hidden role family) so the pipeline runs end to end. They are not human judgement and favour skill-overlap rankers, so numbers from them are only a pipeline check. To produce real results: label pairs at `/admin/label/<dataset_id>` (about 150 pairs, 3-4 hours), freeze the dataset, run `make eval`, and paste the table here.

Pre-stated targets (set before the first real run): hybrid beats baseline by at least 15 points at P@5 on test personas; retrieve+rank p95 under 500 ms; total p95 under 6 s with the LLM; template fallback under 10%; judge faithfulness at least 4.0.

Measured locally (600 jobs, hash embedder, fake LLM, 25 requests): retrieve+rank p95 ≈ 76 ms. LLM latency and cost are only meaningful with a real key; the dashboard reads them from the `llm_calls` table.

## Local setup

```bash
cp .env.example .env            # set SECRET_KEY, ADMIN_EMAILS, LLM_API_KEY (optional)
docker compose up --build       # app on http://localhost:8000, API docs at /docs
```

Without `LLM_API_KEY` a deterministic fake LLM runs, so everything works offline. Register with an email listed in `ADMIN_EMAILS` to see `/admin`.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,embeddings]"
# Postgres with pgvector running, DATABASE_URL set
alembic upgrade head
python -m scripts.seed_jobs
uvicorn app.main:app --reload
```

Evaluation:

```bash
make dataset      # pooled dataset with silver placeholder labels
make eval         # baseline-skill-v1 vs hybrid-v1 with bootstrap CIs
pytest -q         # needs TEST_DATABASE_URL for the integration tests
```

No pgvector available? Set `VECTOR_BACKEND=python`: embeddings are stored as `float[]` and cosine runs in Python. Fine at 600 jobs, not beyond.

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) (Render + Neon, about 20 minutes).

## Roadmap

- Human-labeled evaluation set and published results
- Progressive explanation loading (render ranks first, stream explanations)
- Skill-gap insight: which missing skills unlock the most matches
- Learned ranker from feedback (logistic regression, then LambdaMART)
- Magic-link login, rate limiting, CSRF tokens on forms

## What I would improve next

- The pgvector SQL path (`<=>` queries, HNSW migration) could not be run in my authoring sandbox, which had no pgvector. The CI workflow runs it against a `pgvector/pgvector:pg16` service. Confirm the first CI run is green, or run `VECTOR_BACKEND=pgvector pytest` against the compose database.
- Background tasks are in-process: a crash mid-parse leaves a resume in `parsing`. A retry sweep, then a real queue, is the fix.
- Silver labels must be replaced by human labels before any claim about ranking quality.
- Synthetic jobs make recall claims about real markets impossible; plug a licensed feed into the same `jobs` schema.
