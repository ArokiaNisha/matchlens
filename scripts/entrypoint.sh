#!/bin/sh
# Migrate, seed (idempotent), then serve. Set SEED_ON_START=0 to skip seeding.
set -e
alembic upgrade head
if [ "${SEED_ON_START:-1}" = "1" ]; then python -m scripts.seed_jobs; fi
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers --forwarded-allow-ips="*"
