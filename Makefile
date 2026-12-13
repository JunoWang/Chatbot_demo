.PHONY: install up down api test test-unit lint fmt seed deploy

COMPOSE = docker compose -f infra/docker-compose.yml
API_PORT ?= 8080

install:
	uv sync

up: install
	$(COMPOSE) up -d --wait
	@echo "Postgres ready on localhost:5433"
	uv run uvicorn app.main:app --app-dir backend --port $(API_PORT) --reload

down:
	$(COMPOSE) down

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

seed:
	@echo "seed: filled in by component 1"

deploy:
	infra/deploy.sh
