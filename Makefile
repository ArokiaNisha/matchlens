.PHONY: up down seed test lint eval dataset gen-jobs
up:        ## run app + postgres
	docker compose up --build
down:
	docker compose down
seed:      ## load jobs + embeddings (idempotent)
	python -m scripts.seed_jobs
gen-jobs:  ## regenerate the synthetic corpus
	python scripts/generate_jobs.py --n 600 --seed 7
test:
	pytest -q
lint:
	ruff check .
dataset:   ## build pooled eval dataset with SILVER (placeholder) labels
	python -m scripts.build_eval_dataset --silver
eval:      ## baseline vs hybrid on the latest dataset
	python -m scripts.run_eval
