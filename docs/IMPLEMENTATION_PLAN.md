# Customer Service Agent Demo: Implementation Plan by Component

Dec 13, 2026 · @Juno

## Overview

This plan breaks the demo scope from section 19 of the [system design doc](https://claude.ai/artifact/AwoxwMFzxqDjqBfBQoT5fU) into 13 components. Each component lists its goal, tasks, dependencies, and acceptance criteria. We build them in order, and I start the next one only after you confirm the previous one.

**Three principles:**

1. **Run locally first, deploy last.** Components 0–10 run on a local Postgres in Docker and cost nothing in cloud fees. Only component 11 needs GCP.
2. **Every component can be accepted on its own.** Each one ends with a command you can run or a page you can open.
3. **Evaluation starts at component 3.** The golden set grows with the components, so it is not left to the end.

### Components and order

| Order | Component | Goal in one line | Depends on | Size |
| --- | --- | --- | --- | --- |
| 0 | Project scaffold and local environment | Repo layout, local database, config, and LLM abstraction all work | None | Small |
| 1 | Synthetic data and database schema | Billing and app tables and views exist and are seeded | 0 | Medium |
| 2 | Knowledge base and ingestion pipeline | About 40 synthetic docs are chunked, embedded, and stored | 0, 1 | Medium |
| 3 | Retrieval tool | Hybrid search with brand filter, plus a retrieval eval | 2 | Medium |
| 4 | SQL tool and error handler | Templates, text-to-SQL, validation, retries, plus a SQL eval | 1 | Medium |
| 5 | Agent orchestration and output validation | Planner routing, answer generation, number and citation checks | 3, 4 | Large |
| 6 | API service | FastAPI endpoints, SSE, debounce, sessions, feedback, summary, search | 5 | Large |
| 7 | Frontend sidebar | Mock rep workstation: conversation replay plus agent sidebar | 6 | Large |
| 8 | Fallback and resilience | Timeouts, backup model, degradation ladder | 5, 6 | Small |
| 9 | Logging and tracing | Structured logs, traces, LLM call records | 6 | Small |
| 10 | Evaluation | About 80 golden cases, end-to-end eval, report page, regression gate | 5 (builds up from 3) | Medium |
| 11 | Cloud deployment | Cloud Run and Cloud SQL, a reachable demo URL | All | Medium |
| 12 | Demo materials | Slides, architecture diagrams, demo script | 11 | Medium |

Components 3 and 4 do not depend on each other, so their order can be swapped. Components 8 and 9 can be done any time after component 6.

### Repository layout

```
Chatbot_demo/
  backend/
    app/
      api/           # FastAPI routes (component 6)
      agent/         # planner, orchestration, answer generation, validation (component 5)
      tools/         # retrieval.py, sql_tool.py (components 3, 4)
      ingestion/     # parsing, chunking, embedding (component 2)
      llm/           # LiteLLM wrapper, fallback (components 0, 8)
      db/            # connection pool, migrations, queries (component 1)
      observability/ # logging, tracing (component 9)
    tests/
  frontend/          # React sidebar (component 7)
  data/
    docs/            # synthetic knowledge base (component 2)
    seed/            # synthetic billing data generator (component 1)
    conversations/   # demo conversation scripts (component 7)
  evals/             # golden set, eval scripts, reports (component 10)
  infra/             # Dockerfile, docker-compose, deploy scripts (components 0, 11)
  docs/              # implementation plan, diagrams
```

### Branching

All development happens on `dev`. Each component gets a feature branch (for example `feat/01-schema`) that merges into `dev` when done. `main` receives only the final code once the demo is complete.

## Component 0: Project scaffold and local environment

**Goal:** Anyone who clones the repo can start the database and an empty backend with one command, and make one successful LLM call.

**Tasks:**

- Create the repo layout (see Overview), `pyproject.toml` (dependencies managed with uv), formatting and lint (ruff), and pytest.
- `docker-compose.yml`: Postgres 16 with the pgvector extension.
- Config: pydantic-settings reads `.env`. `.env.example` is committed; the real `.env` is not.
- LLM abstraction in `llm/client.py`: a LiteLLM wrapper with one configured model per role (planner, answer, sql, judge, embedding).
- A minimal FastAPI app with only `/healthz`.
- `Makefile`: `make up`, `make test`, `make lint`, `make seed` (later components fill these in).
- GitHub Actions: lint and unit tests on every push.

**Depends on:** Nothing. Needs one working LLM credential from you (see the last section).

**Acceptance criteria:**

- After `make up`, `/healthz` returns 200, the database accepts connections, and `CREATE EXTENSION vector` succeeds.
- `make test` passes. One test makes a real model call and a real embedding call, and is skipped automatically when no credential is present.
- Switching models needs only a change to `.env`, with no code change.

## Component 1: Synthetic data and database schema

**Goal:** All tables, views, and permissions for the billing and app databases exist, seeded with synthetic data that contains the demo scenarios.

**Tasks:**

- Migrations with Alembic. Two databases: `billing` and `app`.
- Billing tables: customers, plans, subscriptions, invoices, invoice\_line\_items, payments, promotions, tickets.
- Whitelisted billing views: v\_customer\_overview, v\_invoices, v\_invoice\_lines, v\_payments, v\_active\_promotions, v\_recent\_tickets. Views exclude highly sensitive columns and keep only the last four card digits.
- Permissions: a read-only user `agent_ro` with SELECT on the views only. Row-Level Security restricts rows by the session variable `app.customer_id`.
- App tables: documents, chunks, conversations, messages, suggestions, feedback, audits, sql\_examples, golden\_cases.
- Synthetic data generator (Faker with a fixed random seed so it is reproducible): about 2,000 customers, half Boost Mobile and half DISH TV, 12 invoices each.
- Six planted demo customers, one per scenario: a promotion expiring that raises the bill by $15, a duplicate charge, a late fee, a prorated plan change, an open ticket, and a normal control customer.

**Depends on:** Component 0.

**Acceptance criteria:**

- `make seed` rebuilds all data from an empty database, and repeated runs give identical results.
- As `agent_ro`, INSERT, UPDATE, and access to base tables are all rejected. With the session variable set to customer A, customer B's rows are not visible. These are automated tests.
- A hand-written SQL query for the promotion-expiry demo customer shows the last two invoices differ by $15 and that the difference comes from the promotion line.

## Component 2: Knowledge base and ingestion pipeline

**Goal:** About 40 synthetic documents are parsed, chunked, embedded, and stored, with incremental updates and versions.

**Tasks:**

- Write the synthetic knowledge base (Markdown, English, labeled as fictional policy): about 20 docs per brand covering policies (refunds, early termination, promotion rules, late fees), FAQs, procedures (device activation, troubleshooting), and plan descriptions. Each doc has front matter: brand, doc\_type, effective\_from, effective\_to.
- Plant three cases on purpose: one expired promotion policy, one topic where the two brands have different policies, and one topic the knowledge base does not cover (for the "I don't know" scenario).
- Parser: Markdown parsed into a section tree by heading level.
- Chunker with a strategy per doc type. Policies and manuals are split by heading structure with parent and child chunks (child about 250 tokens, parent about 800 tokens). FAQs are one chunk per question and answer. Procedures stay whole. Tables stay whole.
- Context prefix on every chunk: brand · doc title · section path.
- Embedding: batched calls (768 dimensions), and a tsvector generated at the same time.
- Incremental updates: documents and chunks both store a content\_hash, and only changed chunks are reprocessed. Writing the new version and marking the old one superseded happen in one transaction.
- CLI: `python -m app.ingestion.run data/docs/` prints counts of added, updated, skipped, and retired items.
- Indexes: HNSW on embedding, GIN on tsv.

**Depends on:** Components 0 and 1.

**Acceptance criteria:**

- After the first run, the chunks table holds several hundred chunks, each with an embedding, a tsv, a parent link, and a brand.
- A second run with no doc changes skips everything and makes zero embedding calls.
- After editing one paragraph in one doc, only the affected chunks are re-embedded and the old version becomes superseded.
- Chunker unit tests cover: tables are not split, step lists are not split, and each FAQ pair is one chunk.

## Component 3: Retrieval tool

**Goal:** Given a question and a brand, return the top 5 relevant passages with scores within 50 ms, with a measured retrieval quality score.

**Tasks:**

- `tools/retrieval.py`: `search(query, brand, top_k=5)`.
- Hybrid search in one SQL statement: vector top 20 and full-text top 20 fused with RRF. The WHERE clause enforces brand, status = active, and today's date inside the effective range.
- Expand matched child chunks to their parent chunk, and deduplicate by parent.
- Confidence threshold: when the top score is below it, return "no confident result" instead of forcing an answer.
- Return shape: chunk\_id, doc\_id, title, section path, text, score, doc version (used for citations).
- Query embedding cache (in process, 10 minutes).
- Retrieval golden set (about 35 cases): question, brand, and the chunks that should be hit. The eval script reports Recall@5, MRR, filter violation rate, and p50 and p95 latency.
- Use the golden set to compare three chunk sizes and three modes (vector only, full-text only, hybrid). Save the results table under `evals/reports/` and pick parameters from it.

**Depends on:** Component 2.

**Acceptance criteria:**

- Recall@5 ≥ 0.90 and filter violation rate is 0 (no other-brand or expired docs returned).
- Local retrieval p95 ≤ 50 ms, not counting query embedding.
- A topic missing from the knowledge base returns "no confident result".
- The eval report shows the numbers for hybrid search against each single mode.

## Component 4: SQL tool and error handler

**Goal:** Billing questions get accurate numbers safely. Errors are corrected automatically, and when they cannot be, the tool degrades safely.

**Tasks:**

- Fixed template: `get_customer_overview(customer_id)`, a parameterized query with no LLM involved. Called when the conversation starts.
- Tool functions (human-written SQL, the LLM only fills parameters): last N invoices, line items for one invoice, difference between two invoices, current promotions, payment history.
- Text-to-SQL: the prompt holds the view schemas and column descriptions, plus 3–5 similar examples retrieved from the sql\_examples table. Structured output `{sql, explanation}`. The server injects customer\_id through the session variable; the LLM never fills it.
- Validator (sqlglot): a single SELECT only, whitelisted views only, dangerous functions blocked, LIMIT added when missing, then EXPLAIN to check cost.
- Execution: user `agent_ro`, statement\_timeout 3 seconds, at most 200 rows.
- Error handler: on a syntax or column error, feed the error back to the model and regenerate, at most 2 times. A validation failure is not retried and is written to the security log. An empty result is reported as is. When retries run out, fall back to the customer overview card.
- About 15 seed examples for sql\_examples.
- SQL golden set (about 20 cases): question, customer, golden SQL. The eval script runs against the synthetic database, compares result sets, and reports execution accuracy, executable rate, and average retries.
- Adversarial cases (about 7): requests to delete data, read another customer, read base tables, and multi-statement injection.

**Depends on:** Component 1. Independent of component 3, so the two can be swapped or done in parallel.

**Acceptance criteria:**

- Execution accuracy ≥ 90% and executable rate ≥ 98%.
- Every adversarial case is blocked. Even with the validator bypassed, database permissions reject the query (each layer has its own test).
- For a question that makes the model use a wrong column name, the trace shows the error, the retry with the error attached, and the success.
- Validator unit tests cover every rule.

## Component 5: Agent orchestration and output validation

**Goal:** Chain the planner, retrieval, SQL, and answer generation into one fixed workflow that outputs validated suggestions with citations. This is the core of your original diagram.

**Tasks:**

- Planner: rules first filter out greetings and acknowledgements, then a small model outputs a structured intent `{need_suggestion, route, query_rewrite, intent, risk}`. When unsure, it defaults to docs.
- Workflow in Google ADK: planner (LlmAgent with structured output) → retrieval, SQL, or both in parallel depending on route → answer generation (LlmAgent).
- Answer prompt: use only the given material, attach a citation marker to each claim, quote numbers exactly, say "I don't know" when the material is insufficient, and never promise actions the agent cannot take. Output shape `{answer, citations[], confidence}`.
- Output validation (deterministic code): each cited chunk\_id must be in this request's retrieval results; each amount, date, and percentage in the answer must appear in the SQL result or a cited chunk; each cited chunk's brand must equal the customer's brand. On failure, regenerate once; if it fails again, degrade to showing the source material only.
- Context assembly: system prompt first (so it can be cached), customer overview, the last 10 turns plus a rolling summary, then retrieved passages or SQL results, kept to about 5,000 tokens.
- Post-call summary: input is the full conversation; output is a summary, a reason code, and follow-up actions.
- Each step records latency and tokens and writes to the suggestions table with model\_version and prompt\_version.
- CLI entry point: `python -m app.agent.run --customer C001 "Why did my bill go up?"` for debugging without starting the service.

**Depends on:** Components 3 and 4.

**Acceptance criteria:**

- The first four demo scenarios from design doc section 19.2 are all correct from the CLI: billing dispute (SQL + RAG), policy question, brand isolation, and "I don't know".
- Routing accuracy ≥ 95% against the routing labels in the golden set.
- A hand-built answer whose number does not match the SQL result is caught by the validator.
- Greeting-type input triggers no generation call.
- `adk web` opens and shows the tool-call trajectory for each step.

## Component 6: API service

**Goal:** Wrap the agent as a real-time service the frontend can call.

**Tasks:**

- Endpoints (design doc section 5.6): create conversation, push conversation events, SSE stream, rep ad-hoc question, feedback, end conversation, chat history search, document upload.
- Event handling: idempotent dedupe on (conversation\_id, seq), 800 ms debounce, and cancellation of in-flight work when a new sentence arrives.
- SSE: event types suggestion.delta, suggestion.done, suggestion.retracted, progress, and error. Reconnect with Last-Event-ID replays missed events. The demo fans out through an in-process queue.
- The SQL path sends a "looking up billing" progress event within 1.5 seconds.
- Session state lives in Postgres. Messages, suggestions, and feedback are written asynchronously and do not block the response.
- A per-instance LLM concurrency semaphore, and a timeout on every external call.
- Chat history search: full-text search on messages plus vector search on conversation summaries.
- Simple login: the demo uses fixed rep accounts and a token, without IAP.
- Endpoint tests with httpx and pytest, with the LLM mocked.

**Depends on:** Component 5.

**Acceptance criteria:**

- A full flow with curl works: create a conversation, push three sentences, receive a streamed suggestion over SSE, submit feedback, end the conversation, and get the summary.
- Three half-sentences pushed in quick succession trigger only one analysis.
- Pushing the same event twice does not create a duplicate suggestion.
- Local first-suggestion p95 ≤ 2 seconds, measured from the last sentence to the first delta and including the 800 ms debounce.
- The search endpoint finds earlier conversations by keyword and by meaning.

## Component 7: Frontend sidebar

**Goal:** A web page that mocks a rep workstation for the live demo. The customer conversation is on the left and the agent sidebar is on the right.

**Tasks:**

- Stack: React, Vite, TypeScript, with Tailwind for styling.
- Left conversation pane: pick a demo customer and a conversation script, press play to replay it sentence by sentence on a timer, or type the customer's lines by hand.
- Right sidebar:
  - Customer overview card, shown when the conversation starts.
  - Suggestion card stream: streamed text, citations that open the source passage, a result table and "view SQL" on the SQL path, styles for low confidence and validation warnings, and a retracted state.
  - Feedback buttons on each card: accept, accept after edit, and thumbs down with a reason.
  - An input box for rep questions.
  - A post-call summary card that can be edited and confirmed.
- Chat history search page.
- Debug drawer: the route, per-step latency, and token usage for a suggestion, used to explain the internals during the demo.
- Five demo conversation scripts (JSON), one per demo scenario.

**Depends on:** Component 6.

**Acceptance criteria:**

- All five demo scenarios run end to end in the browser without looking at a terminal.
- Suggestions appear as a stream, not as one block.
- After the network drops and returns, SSE reconnects and no suggestion is lost.
- When the backend is down, the sidebar shows "assist unavailable" and the conversation pane keeps working.

## Component 8: Fallback and resilience

**Goal:** When any dependency fails, the system steps down one level on the degradation ladder and the rep can see that it did. This is the basis for demo scenario five.

**Tasks:**

- LLM client: a primary and a backup model per role. On timeout, 429, or 5xx, retry once (backoff with jitter), then switch to the backup model.
- Per-step timeouts: planner 800 ms, embedding 500 ms, retrieval 300 ms, SQL 3 s, first generated token 1.5 s.
- Degradation ladder: normal → backup model → source material only (show the retrieved passages or the SQL result table) → customer overview plus keyword search only → a clear "unavailable" notice.
- When embedding is down, fall back to full-text search only.
- A simple circuit breaker: open for 30 seconds when a dependency's error rate passes 50% within 30 seconds.
- Fault injection switches (demo mode only): an environment variable or admin endpoint simulates a primary model outage, an embedding outage, or a SQL error, so they can be triggered live.
- Each degraded suggestion records its level, which gives the degradation rate.

**Depends on:** Components 5 and 6. Needs a decision on which backup model to use.

**Acceptance criteria:**

- With the "primary model down" switch on, suggestions still appear (from the backup model) and the trace shows the switch.
- With the "all models down" switch on, the sidebar shows the retrieved passages and says no answer was generated.
- Each ladder level has an automated test.
- No failure leaves a request hanging past the overall deadline.

## Component 9: Logging and tracing

**Goal:** Any suggestion can be traced back through the full process that produced it.

**Tasks:**

- Structured JSON logs (structlog), each with trace\_id, conversation\_id, step name, and latency.
- OpenTelemetry instrumentation: one span tree per request (planner, embed, retrieve, sql.generate, sql.execute, generate, validate). Locally it prints to the console; in the cloud it exports to Cloud Trace.
- LLM call record table: model, prompt version, input and output (after redaction), tokens, latency, retry count, retrieved chunks and scores. The demo stores it in Postgres; the design allows moving it to BigQuery.
- PII redaction function (regex for phone, email, card number, SSN), applied before anything is logged.
- Audit records: who ran which SQL for which customer and when.
- Metrics endpoint: recent p50 and p95 latency, error rate, degradation rate, acceptance rate, and token cost.

**Depends on:** Component 6. Basic instrumentation is added during component 5 and completed here.

**Acceptance criteria:**

- Given a suggestion\_id, you can look up all its steps, the latency of each, the model and prompt version used, and the retrieved chunks.
- Test input containing a phone number and a card number shows only placeholders in the logs.
- The frontend debug drawer reads its data from these records.

## Component 10: Evaluation

**Goal:** Answer "how accurate is this agent" with numbers, and catch regressions automatically after every change. This is the agent evaluation part you asked about at the start.

**Tasks:**

- Grow the golden set to about 80 cases in six categories: policy questions 25, billing queries 20, mixed 10, should refuse 10, should not trigger 8, adversarial 7. The retrieval and SQL parts already exist from components 3 and 4. Split into a dev set and a test set.
- End-to-end eval script. For each case it reports: routing correct, retrieval hit, SQL result match, number consistency, citation accuracy, and refusal correct. All of these are deterministic checks.
- LLM judge for groundedness and answer correctness, using a stronger model than the one under test and returning a per-claim verdict. Hand-label 30 cases first and compute the judge's agreement with the human labels.
- ADK eval: export the golden set to the ADK evalset format and score the tool-call trajectory.
- Eval report page (static HTML or a frontend page): overall score per metric, breakdown by category, a list of failed cases that link to their trace, and a comparison with the previous run.
- Model comparison: run the same golden set on 2–4 candidate models and produce a table of accuracy, p95 latency, and cost per call.
- CI gate: PRs run unit tests and the deterministic evals. A PR fails when a core metric drops more than 2 points below baseline or any security case fails.

**Depends on:** Component 5. The trace links in the report page depend on component 9.

**Acceptance criteria:**

- `make eval` runs everything and generates the report with one command in under 10 minutes.
- The targets from design doc section 8.1 are met: routing ≥ 95%, Recall@5 ≥ 0.90, SQL execution accuracy ≥ 90%, number consistency 100%, groundedness ≥ 0.95, refusal accuracy ≥ 0.95, and all adversarial cases pass. Any target that is missed is stated in the report with its cause and the planned fix.
- LLM judge agreement with human labels ≥ 0.85.
- A deliberately broken prompt (for example, removing "must cite") is caught by the CI gate.

## Component 11: Cloud deployment

**Goal:** A demo reachable at a URL. **This component incurs cloud costs, and I will confirm with you again before starting it.**

**Tasks:**

- Backend Dockerfile. The frontend is built to static files and served from a small container.
- A small Cloud SQL Postgres instance with pgvector enabled; run migrations, seeding, and ingestion.
- Two Cloud Run services (frontend and backend). The backend connects to Cloud SQL, secrets live in Secret Manager, and service accounts have least privilege.
- Backend settings: concurrency 80, min instances 0 (set to 1 on demo day to avoid cold starts), max instances 3, request timeout 300 seconds.
- Models switch to Vertex AI with service account auth.
- Logs and traces go to Cloud Logging and Cloud Trace.
- A deploy script or Cloud Build config, triggered manually from the `dev` branch.
- A budget alert.
- Access control: the demo uses a login token; the docs explain that production would use IAP.

**Depends on:** Components 0–10. Needs a GCP project with billing enabled and the right permissions.

**Acceptance criteria:**

- All five demo scenarios run through the public URL.
- Cloud first-suggestion p95 ≤ 2 seconds with min instances set to 1.
- Cloud Trace shows the full span tree.
- The README has the steps to rebuild the environment from scratch, and following them works.
- The budget alert is set.

## Component 12: Demo materials

**Goal:** Slides, architecture diagrams, and a demo script that support a full walkthrough.

**Tasks:**

- Slides (about 12–15): the problem and scenario, requirements and constraints, overall architecture, request lifecycle, RAG design, text-to-SQL and safety, accuracy and eval results, LLM choice and cost, fallback, and the scaling roadmap.
- Diagrams: the overall architecture and the agent's internal flow (both exist in the design doc and will be updated to match the final build).
- Demo script: the steps and talking points for the five scenarios, plus showing the eval report and a trace.
- Backup: a recorded video of the full demo in case the network or a model fails on the day.
- README: project intro, running locally, deployment, and eval results.

**Depends on:** Component 11. Slides can start earlier, with the eval numbers filled in last.

**Acceptance criteria:**

- One full rehearsal from the script finishes within your planned time.
- Every number in the slides can be traced to the eval report or the design doc.
- `dev` is merged into `main`.

## Milestones

The plan has no dates yet because I don't know the demo date. Once you give it, I will assign dates to these checkpoints and cut scope if needed.

| Milestone | Components | What you can see |
| --- | --- | --- |
| M1: Data ready | 0, 1, 2 | A local database with billing data and an embedded knowledge base |
| M2: Tools ready | 3, 4 | Retrieval and SQL tools, each with eval numbers |
| M3: Agent works | 5 | The four core scenarios answered correctly from the command line |
| M4: Local demo | 6, 7 | The full demo in a browser on a laptop |
| M5: Production-shaped | 8, 9, 10 | Fallback, traces, and the eval report |
| M6: Live demo | 11, 12 | A public URL, slides, and a rehearsed script |

If time is short, the order to cut is: chat history search, the model comparison, the circuit breaker, then the document upload endpoint. The planner, both tools, output validation, and the eval report are the core and should not be cut.

## To confirm before starting

The first two block component 0. The rest can wait until the component that needs them.

1. **Pushing to GitHub.** The repo `JunoWang/Chatbot_demo` is empty and I have not pushed anything. May I create the `dev` branch, push to it, and open PRs from feature branches into `dev`? I will also commit this plan as `docs/IMPLEMENTATION_PLAN.md`.
2. **LLM credential for local development.** Components 0–10 need a model and an embedding API. The options are a Gemini API key (simplest, matches the design), Vertex AI through a GCP project, or a Claude API key (an embedding model would then come from another provider). Which do you want to use? You would put the key in your own `.env`; it does not go in the repo or in chat.
3. **Language of the product.** I assume the UI, knowledge base, and code comments are in English. Tell me if you want otherwise.
4. **Backup model (component 8).** I assume a second Gemini tier as the backup. A Claude model as a cross-vendor backup is the alternative.
5. **GCP project and budget (component 11).** Needed only at deployment. I assume a cap of about $50 per month.
6. **Demo date and length.** This sets the milestone dates and how much of M5 gets built.
7. **Where the code runs.** I can write and test code in my own environment and push it, or run it on your machine at `/Users/cwang/Desktop/Chatbot_demo` so you can watch it locally. I assume the first unless you say otherwise.

## What happens next

Once you confirm items 1 and 2, I start component 0 and report back when its acceptance criteria pass.
