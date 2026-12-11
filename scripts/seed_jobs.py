"""Load data/jobs.seed.jsonl, create default ranking configs, embed jobs.  python -m scripts.seed_jobs"""

from app.db.session import SessionLocal
from app.retrieval.embedder import get_embedder
from app.services.seed import seed_jobs


def main() -> None:
    embedder = get_embedder()
    with SessionLocal() as db:
        inserted, embedded = seed_jobs(db, embedder)
    print(f"jobs inserted: {inserted}; embeddings written: {embedded} (model={embedder.name})")


if __name__ == "__main__":
    main()
