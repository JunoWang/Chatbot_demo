.PHONY: fe-install fe-dev fe-build fe-test e2e install db migrate ingest eval eval-e2e eval-ci eval-baseline eval-models eval-judge eval-adk eval-report eval-retrieval eval-sql eval-routing adk-web up down api test test-unit lint fmt seed deploy teardown
export PYTHONPATH := $(CURDIR)/backend

COMPOSE = docker compose -f infra/docker-compose.yml
API_PORT ?= 8080

install:
	uv sync

db: install
	@if docker info >/dev/null 2>&1; then $(COMPOSE) up -d --wait && echo "Postgres (docker) on localhost:5433"; \
	else uv run python infra/localdb.py && echo "Postgres (pgserver, no docker) in .pgdata/"; fi

up: db
	uv run uvicorn app.main:app --app-dir backend --port $(API_PORT) --reload --timeout-graceful-shutdown 3

fe-install:
	cd frontend && npm install

fe-dev:
	cd frontend && npx vite --port 5173

fe-build:
	cd frontend && npm run build

fe-test:  ## frontend type check + component tests (jsdom)
	cd frontend && npx tsc -b && npx vitest run

e2e:  ## browser tests in the installed Chrome; own backend on :8091/:8092, own databases
	cd frontend && npx playwright test

down:
	-$(COMPOSE) down 2>/dev/null
	-uv run python infra/localdb.py --stop

test:
	uv run pytest -q

test-unit:
	uv run pytest -q -m "not db and not llm"

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

migrate:
	uv run alembic -c backend/app/db/alembic.ini -n billing upgrade head
	uv run alembic -c backend/app/db/alembic.ini -n app upgrade head

seed: migrate
	uv run python -m app.db.seed
	uv run python -m app.ingestion.run data/docs/
	uv run python -m app.tools.sql_examples

adk-web:
	uv run adk web backend/adk_agents --port 8090

eval-routing:
	uv run python evals/routing_eval.py

eval-sql:
	uv run python evals/sql_eval.py

eval-retrieval:
	uv run python evals/retrieval_eval.py --compare

# Everything, one command: component evals, end-to-end, ADK trajectory, judge (with a key),
# report (evals/reports/index.html) and the regression gate.
eval:
	uv run python evals/retrieval_eval.py --compare
	uv run python evals/sql_eval.py
	uv run python evals/routing_eval.py
	uv run python evals/e2e_eval.py
	uv run python evals/adk_eval.py --export --run
	uv run python evals/judge.py --agreement --run latest-llm
	uv run python evals/report.py
	uv run python evals/gate.py

eval-e2e:
	uv run python evals/e2e_eval.py

# What CI runs: no model key, deterministic checks only, then the gate.
eval-ci:
	uv run python evals/e2e_eval.py --offline --no-persist
	uv run python evals/gate.py --mode offline

eval-baseline:
	uv run python evals/gate.py --update

eval-models:
	uv run python evals/compare_models.py

eval-judge:
	uv run python evals/judge.py --agreement

eval-adk:
	uv run python evals/adk_eval.py --export --run

eval-report:
	uv run python evals/report.py

ingest:
	uv run python -m app.ingestion.run data/docs/

deploy:  ## GCP_PROJECT=... ; Cloud Run + Cloud SQL + Vertex AI
	infra/deploy.sh

teardown:  ## GCP_PROJECT=... make teardown ACTION=stop|start|delete
	infra/teardown.sh $(ACTION)
