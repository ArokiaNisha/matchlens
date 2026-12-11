"""Build the pooled evaluation dataset.  python -m scripts.build_eval_dataset [--silver]

--silver fills labels with heuristic placeholders so the pipeline runs end to end. These are NOT human
labels; relabel through /admin/label/<dataset_id> before quoting any result.
"""

import argparse

from app.db.session import SessionLocal
from app.evaluation.dataset import apply_silver_labels, build_dataset
from app.retrieval.embedder import get_embedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--silver", action="store_true")
    ap.add_argument("--name", default="matchlens-eval")
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    with SessionLocal() as db:
        ds = build_dataset(db, get_embedder(), args.name, args.version)
        print(f"dataset {ds.id} created")
        if args.silver:
            print(f"silver-labeled {apply_silver_labels(db, ds.id)} pairs (placeholders, not human labels)")


if __name__ == "__main__":
    main()
