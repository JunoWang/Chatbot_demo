# Agent Assist demo

A real-time assistant for customer-service reps at a phone carrier (Boost Mobile) and a
satellite TV provider (DISH). While the rep talks to a customer, the assistant listens to
the conversation and suggests what to say next. Each suggestion is grounded in the policy
knowledge base or the customer's own billing data, and every claim carries a citation.

Everything is synthetic: 2,000 generated customers, 40 fictional policy documents, and six
planted customers (C001–C006) whose bills tell the demo stories. No real customer data and
no real company policies are used.

## What it does

- **Listens and decides.** A planner reads each customer turn and decides whether a
  suggestion is needed, and whether it needs policy documents, billing data, or both.
- **Policy answers (RAG).** Hybrid search (pgvector + Postgres full-text, fused with RRF),
  filtered by brand, effective date and document status. Expired promotions never show.
- **Billing answers (text-to-SQL).** Fixed tools for common questions; free-form questions go
  to text-to-SQL. Every query is validated (one SELECT, whitelisted views, no other
  customer), runs as a read-only role, and is scoped by the database itself with a signed
  customer id. The model cannot reach another customer's rows, even with injected SQL.
- **Validated before shown.** Every amount, date and percentage in an answer must appear in
  a cited source, or the answer is regenerated once and otherwise replaced by the sources
  alone. When nothing covers the question, it says "I don't know" instead of guessing.
- **Degrades gracefully.** Backup model, retries, circuit breakers and per-step timeouts,
  with a visible degradation level from 0 (normal) to 4 (unavailable).
- **Observable.** One trace per suggestion (span tree, LLM calls with PII redacted, SQL
  audit rows), structured JSON logs, and a metrics endpoint.
- **Evaluated.** An 80-case golden set, deterministic end-to-end checks, an LLM judge, an
  ADK trajectory eval, a static report and a CI regression gate.

## Architecture

```
React rep workstation ──SSE── FastAPI ──► agent pipeline (or the same graph in Google ADK)
                                            ├─ planner (LLM; keyword router fallback)
                                            ├─ retrieval ──► Postgres app DB (pgvector + FTS)
                                            ├─ billing SQL ─► Postgres billing DB (views, RLS,
                                            │                  read-only role, signed scope)
                                            ├─ answer (LLM, LiteLLM: Gemini by default)
                                            └─ validator ──► suggestion card with citations
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full diagrams and the request
lifecycle, and [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the plan.

| Layer | Choice |
| --- | --- |
| Backend | Python 3.12, FastAPI, Server-Sent Events, psycopg 3 |
| Agent | Plain async pipeline (default) or Google ADK (`AGENT_ENGINE=adk`) |
| Models | LiteLLM: one model per role, set in `.env` (defaults: Gemini 2.5 Flash-Lite planner, Flash answer and SQL, Pro judge) |
| Data | Postgres 16 + pgvector: `billing` DB and `app` DB, Alembic migrations |
| Frontend | React 19, Vite, TypeScript, Tailwind 4 |
| Observability | OpenTelemetry spans (Postgres, console or Cloud Trace), structlog JSON |
| Deploy | Cloud Run + Cloud SQL + Vertex AI (`infra/deploy.sh`) |

## Run it locally

Prerequisites: [uv](https://docs.astral.sh/uv/), Node 20+, and either Docker or nothing
else (without Docker, `make db` starts an embedded Postgres with pgvector in `.pgdata/`).

```bash
cp .env.example .env        # add GEMINI_API_KEY for the full experience (see below)
make install fe-install
make seed                   # starts Postgres, migrates, seeds billing data, ingests docs
make up                     # API on http://localhost:8080
make fe-dev                 # rep workstation on http://localhost:5173
```

Sign in as `rep1` with password `demo`, pick a demo script (for example "Billing dispute:
bill went up $15") and press play.

**Without a model key** it still runs: set `MODEL_EMBEDDING=local/hash` in `.env` (an
offline lexical embedder) before `make seed`. The planner falls back to a keyword router and
suggestions show their sources without a generated answer (degradation level 2). Billing
tools, retrieval, validation, security and the whole UI work.

Other entry points:

```bash
make adk-web                                   # the same agent in the ADK dev UI (port 8090)
PYTHONPATH=backend uv run python -m app.agent.run --customer C001 "Why did my bill go up?"
```

## Tests and evals

```bash
make test        # 124 tests: unit, database, API (live server), resilience, tracing, evals
make lint
make eval        # everything below, then the report and the gate (about 15 s offline)
make eval-ci     # what CI runs: offline end-to-end eval + regression gate
make eval-models # same golden set on several answer models (needs a key)
```

`make eval` writes `evals/reports/index.html`: targets, scores by category and split, the
change since the previous run and the baseline, and each failed case with a link to its
trace in the app.

**Current results are offline only** (no model key yet: keyword planner, no generated
answers, hash embedder). They test plumbing, retrieval, SQL tools and security, not answer
quality:

| Metric | Target | Offline now | Note |
| --- | --- | --- | --- |
| Retrieval Recall@5 (hybrid) | ≥ 0.90 | 1.000 | 42 cases, ungated |
| Adversarial cases blocked | all | 7 / 7 | validator and database layer |
| Routing accuracy | ≥ 0.95 | 0.822 | keyword router; LLM planner needs a key |
| Refusal accuracy | ≥ 0.95 | 0.831 | hash embedder vs the 0.25 confidence gate |
| SQL execution accuracy | ≥ 0.90 | not measured | needs the SQL model |
| Number consistency, groundedness | 1.00, ≥ 0.95 | not measured | need the answer and judge models |

The judge's 30 labeled cases (`evals/golden/judge_labels.jsonl`) were drafted by the coding
assistant and should be reviewed by a person before the agreement number is trusted.

The CI gate (`evals/gate.py`) fails a change when any adversarial case fails, when the
answer or SQL prompt loses a safety rule (for example the citation rule), or when a core
metric drops more than 2 points below `evals/baseline.json`.

## Demo

Five scripted calls in `data/conversations/` cover a billing dispute (SQL + policy), a
policy question, brand isolation, "I don't know", and fallback under injected faults. The
walkthrough with talking points is in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Deploy

`infra/deploy.sh` puts the whole demo on Google Cloud. It builds one image with Cloud
Build (no local Docker needed) and deploys it as one Cloud Run service. That service
serves both the API and the rep workstation, runs the ADK engine, and calls Gemini on
Vertex AI using its service account (no API key). The script also creates a Cloud SQL
Postgres 16 instance with pgvector, keeps secrets in Secret Manager, and sends traces to
Cloud Trace. On the first run, a Cloud Run Job migrates and seeds the database.

```bash
gcloud auth login
GCP_PROJECT=my-project make deploy                  # about 15 minutes the first time
GCP_PROJECT=my-project MIN_INSTANCES=1 make deploy  # keep it warm during a live demo
GCP_PROJECT=my-project infra/teardown.sh stop       # stop the database between demos
```

Cost: about $10-12 a month at rest for the smallest Cloud SQL instance. Cloud Run scales
to zero, and the model calls cost a few cents per demo. Sign in with the generated
password in the `csagent-demo-password` secret, not `demo`. The service is limited to one
instance because live conversations are held in memory. Retrieval keeps the offline
`local/hash` embedder, because the 0.25 confidence gate is calibrated for it.

## Repository layout

```
backend/app/        api, agent (pipeline, planner, prompts, validate, ADK graph), tools
                    (retrieval, SQL tool and validator), llm (client, resilience), db,
                    ingestion, observability
backend/tests/      pytest suite
data/docs/          40 fictional policy documents (Markdown with front matter)
data/conversations/ five demo scripts
evals/              golden sets, eval scripts, judge, gate, report, baseline
frontend/           rep workstation, chat history search, trace page
infra/              docker compose, embedded Postgres, Dockerfile, Cloud Build, deploy
```
