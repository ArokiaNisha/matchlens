import os

# Must run before `app` is imported: settings are read at import time.
os.environ.setdefault("EMBEDDER", "hash")
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("SECRET_KEY", "test-secret")
os.environ.setdefault("ADMIN_EMAILS", "admin@test.dev")
if os.environ.get("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]

import pytest  # noqa: E402

HAS_DB = bool(os.environ.get("TEST_DATABASE_URL"))


def pytest_collection_modifyitems(config, items):
    if HAS_DB:
        return
    skip = pytest.mark.skip(reason="set TEST_DATABASE_URL to run integration tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def db_ready():
    """Fresh schema through the real Alembic migration, then the real seed script."""
    from alembic.config import Config
    from sqlalchemy import text

    from alembic import command
    from app.db.session import SessionLocal, engine
    from app.retrieval.embedder import get_embedder
    from app.services.seed import seed_jobs

    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    command.upgrade(Config("alembic.ini"), "head")
    with SessionLocal() as db:
        seed_jobs(db, get_embedder())
    return True


@pytest.fixture()
def client(db_ready):
    from fastapi.testclient import TestClient

    from app.llm.client import set_llm_client
    from app.llm.fake import FakeLLMClient
    from app.main import create_app

    set_llm_client(FakeLLMClient())
    with TestClient(create_app()) as c:
        yield c
    set_llm_client(None)
