# Deployment: Render + Neon (free tiers)

Free-tier limits change. Check each provider's current pricing page before you start.

## 1. Database (Neon)

1. Create a Neon project (Postgres 16) and a database named `matchlens`.
2. In the SQL editor run `CREATE EXTENSION IF NOT EXISTS vector;` (the migration also does this, but running it first confirms support).
3. Copy the connection string. Hosted URLs start with `postgres://` or `postgresql://`; the app rewrites them to the `psycopg` driver automatically. Keep `?sslmode=require` on the end.

## 2. LLM key (Groq)

Create an API key in the Groq console. Models are configurable with `LLM_FAST_MODEL` and `LLM_JUDGE_MODEL`; check the console for current names and free-tier rate limits. Update `PRICES_USD_PER_MTOK` in `app/llm/client.py` if you change models, or cost will show as 0.

## 3. Web service (Render)

1. Push the repository to GitHub.
2. Render → New → Blueprint → select the repo (it reads `render.yaml`), or create a Docker web service by hand.
3. Set environment variables:

| Variable | Value |
| --- | --- |
| `DATABASE_URL` | Neon connection string |
| `SECRET_KEY` | long random string (Blueprint generates one) |
| `LLM_API_KEY` | Groq key |
| `ADMIN_EMAILS` | your email |
| `COOKIE_SECURE` | `true` |
| `VECTOR_BACKEND` | `pgvector` |
| `EMBEDDER` | `fastembed` |

4. Deploy. The container runs `alembic upgrade head`, seeds 600 jobs (idempotent), then starts Uvicorn. The first boot embeds jobs and can take a few minutes; later boots skip it.
5. Check `https://<service>.onrender.com/readyz` returns `{"status":"ready","jobs":600}`.
6. Register with your `ADMIN_EMAILS` address and open `/admin`.

## Memory

fastembed with `bge-small` needs roughly 300-500 MB. If the free instance runs out of memory, either upgrade the instance or set `EMBEDDER=hash` (lexical only, quality drops; use for smoke tests, not for users).

## Cold starts

Free web services sleep after inactivity and take 30-60 s to wake. Open the URL a few minutes before a demo or a tester session. A free uptime pinger on `/healthz` avoids sleep, subject to the provider's terms.

## Alternatives

- **Railway / Fly.io:** same Dockerfile. Fly needs a `fly.toml` and `fly secrets set` for the variables above.
- **No pgvector:** set `VECTOR_BACKEND=python` before the first migration. The migration then creates `float[]` columns instead.

## Operations checklist

- `GET /healthz` for liveness, `GET /readyz` for database readiness.
- Every response has `X-Request-ID`; the same ID is in JSON logs and in `llm_calls.request_id`.
- Back up with `pg_dump` before schema changes; migrations are Alembic only.
- Rotate `SECRET_KEY` to log everyone out.
