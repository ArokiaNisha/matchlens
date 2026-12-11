# Evaluation protocol

## Question

Does hybrid retrieval with weighted ranking (**B**, `hybrid-v1`) put more relevant jobs in the top k than skill overlap alone (**A**, `baseline-skill-v1`), judged by humans?

## Systems

- **A, baseline:** same hard filters as B, then rank by required-skill coverage (ties: newer, then ID).
- **B, improved:** hard filters → vector + full-text candidates → Reciprocal Rank Fusion → weighted score of semantic, skill, role, seniority, location, salary and recency.

Filters are shared on purpose, so any difference comes from ranking and not from which jobs were allowed.

## Dataset

- 10 personas in `data/eval/personas.json`: 5 `dev`, 5 `test`. Replace some with real, consenting testers (anonymize names).
- Pool per persona: A's top 10 ∪ B's top 10 ∪ 3 random jobs, shuffled. The labeler does not see which system produced a pair.
- Labels: **2** you would tell this person to apply today; **1** plausible with a notable gap; **0** wrong role or unsuitable.
- Build: `python -m scripts.build_eval_dataset` (add `--silver` only to smoke-test the pipeline).
- Label at `/admin/label/<dataset_id>`. Human labels overwrite silver ones and the dashboard shows the labeler mix.
- Double-label about 20% (`second_label`) and report Cohen's kappa (`app/evaluation/metrics.py`).
- Freeze the dataset (`frozen = true`) before reporting. A new labeling round is a new `version`.

## Metrics

| Metric | Definition |
| --- | --- |
| P@5, P@10 | Label-2 jobs in top k ÷ k. A `_lenient` variant also counts label 1 |
| recall@10 | Label-2 jobs in top 10 ÷ label-2 jobs in the labeled pool (pooled recall, not corpus recall) |
| nDCG@10 | Graded gains 0, 1, 2 (`2^g − 1`) |
| unlabeled@10 | Top-10 jobs with no label. Counted as irrelevant (conservative); a high value means the dataset needs a new pool |

## Procedure

1. Tune weights on **dev** personas only. Create a new config for every change (`POST /api/v1/admin/ranking-configs`); configs are immutable.
2. Run `python -m scripts.run_eval --a baseline-skill-v1 --b <config>`.
3. Report **test** personas only: means with 95% paired-bootstrap CIs over personas (1,000 resamples, seeded).
4. With 5 test personas the intervals are wide. If the CI includes 0, say "inconclusive".

## Reproducibility

Each run stores `git_sha`, `seed`, the config ID and dataset ID. Recency uses a fixed evaluation date (`EVAL_NOW = 2026-12-01`), so results do not drift over time. Re-running the same inputs gives identical metrics (covered by an integration test).

## Explanation quality

- **Grounding score** (code): share of claims with valid evidence IDs and allowed skills and numbers.
- **LLM judge** (different, larger model): faithfulness, specificity, usefulness, 1-5. `POST /api/v1/admin/judge/sample` rates unrated live explanations; `--judge` rates a sample inside an evaluation run.
- Calibrate the judge: have a human rate about 30 explanations and report the Spearman correlation. Human ratings stay the source of truth.

## Live feedback

Relevance rate = relevant ÷ all labeled feedback; lenient also counts partial. This is biased toward users who bother to click, so treat it as a trend, not an accuracy figure.

## Known limits

- Synthetic jobs: results say nothing about real market quality.
- Small persona count: wide intervals.
- Silver labels favour skill-overlap rankers and must not be quoted.
- Hash embedder (CI) is lexical; quote results only from the `fastembed` embedder.
