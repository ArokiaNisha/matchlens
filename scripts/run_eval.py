"""Run baseline and hybrid configs on a dataset and print the comparison.  python -m scripts.run_eval [--judge]"""

import argparse

from sqlalchemy import select

from app.db.models import EvaluationDataset, RankingConfig
from app.db.session import SessionLocal
from app.evaluation.runner import compare_runs, run_eval, start_run
from app.llm.client import get_llm_client
from app.retrieval.embedder import get_embedder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="dataset id (default: latest)")
    ap.add_argument("--a", default="baseline-skill-v1")
    ap.add_argument("--b", default="hybrid-v1")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--scope", default="split:test")
    args = ap.parse_args()
    embedder, llm = get_embedder(), get_llm_client()
    with SessionLocal() as db:
        ds = db.get(EvaluationDataset, args.dataset) if args.dataset else db.scalar(
            select(EvaluationDataset).order_by(EvaluationDataset.created_at.desc()))
        runs = []
        for name in (args.a, args.b):
            cfg = db.scalar(select(RankingConfig).where(RankingConfig.name == name))
            run = start_run(db, ds.id, cfg.id, judge=args.judge)
            runs.append(run_eval(db, run, embedder, llm, args.judge))
            print(f"{name}: {runs[-1].status} {runs[-1].error or ''}")
        print(f"\n{args.a} -> {args.b} on {args.scope} (mean over personas; diff with 95% paired-bootstrap CI)")
        for metric, d in compare_runs(db, runs[0], runs[1], args.scope).items():
            if d["a"] is None:
                continue
            print(f"{metric:14s} {d['a']:.3f} -> {d['b']:.3f}  diff {d['mean_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] n={d['n']}")


if __name__ == "__main__":
    main()
