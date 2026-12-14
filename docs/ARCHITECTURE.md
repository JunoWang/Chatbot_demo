# Architecture

This describes the system as built (components 0–10). Cloud deployment (component 11) is
scripted in `infra/` but not yet run.

## System

```mermaid
flowchart LR
  subgraph Browser
    UI["Rep workstation<br/>React · Vite"]
  end
  subgraph API["FastAPI (uvicorn)"]
    R["routes<br/>auth · SSE stream · ask · feedback · search · trace · metrics"]
    S["ConversationService<br/>dedupe · debounce · cancel · validate-then-stream"]
    B["EventBus<br/>fan-out · replay from sse_events"]
  end
  subgraph Agent["Agent turn"]
    P["planner"]
    G["gather (parallel)"]
    RT["retrieval tool"]
    SQ["billing SQL tool"]
    A["answer"]
    V["validator"]
  end
  subgraph Data["Postgres 16 + pgvector"]
    APP[("app DB<br/>documents · chunks · conversations<br/>suggestions · feedback · spans · llm_calls · audits")]
    BILL[("billing DB<br/>customers · invoices · payments …<br/>security_barrier views · RLS")]
  end
  LLM["LiteLLM<br/>Gemini (primary + backup per role)"]

  UI -->|"POST /events · /ask"| R
  R --> S --> P --> G
  G --> RT --> APP
  G --> SQ -->|"agent_ro role · signed customer scope"| BILL
  G --> A --> V --> S
  S --> B -->|"SSE: progress · delta · suggestion"| UI
  P -.-> LLM
  A -.-> LLM
  SQ -.-> LLM
  RT -.->|"query embedding"| LLM
  S -->|"messages · suggestions (background)"| APP
```

## One suggestion, step by step

```mermaid
sequenceDiagram
  autonumber
  participant UI as Rep UI
  participant API as API / service
  participant PL as Planner
  participant RT as Retrieval
  participant SQ as Billing SQL
  participant AN as Answer model
  participant VA as Validator

  UI->>API: customer turn (idempotent seq)
  Note over API: debounce 800 ms, cancel a stale analysis
  API->>PL: last turns
  PL-->>API: need_suggestion, route, tool, query (0.8 s budget, keyword router on failure)
  par docs
    API->>RT: hybrid search (vector + FTS, RRF), brand/date/status filter
    RT-->>API: passages or "not confident"
  and billing
    API->>SQ: tool or text-to-SQL → validate → EXPLAIN → run as agent_ro
    SQ-->>API: rows (or overview card on failure)
  end
  API-->>UI: progress events
  API->>AN: passages [D1..D5] + billing rows [S1]
  AN-->>API: answer + citations (JSON)
  API->>VA: numbers, citations, brand
  alt valid
    VA-->>API: ok
  else invalid
    API->>AN: regenerate once with the errors
    Note over API: still invalid → sources only (level 2)
  end
  API-->>UI: streamed deltas, then the final suggestion card
```

The ADK version (`AGENT_ENGINE=adk`, `backend/app/agent/adk_agent.py`) runs the same steps as
a `SequentialAgent`: context → planner `LlmAgent` → gather `BaseAgent` (emits
`search_knowledge_base` / `billing_lookup` function calls) → answerer `LlmAgent` →
validator. The ADK eval scores those tool calls against the golden set.

## Safety layers for billing data

```mermaid
flowchart TB
  Q["model-written SQL"] --> V1{"validator<br/>one SELECT · whitelisted views<br/>no pg_* / set_config · no other customer id · LIMIT ≤ 200"}
  V1 -->|rejected| AUD["audit row: sql.blocked"]
  V1 -->|ok| V2{"EXPLAIN cost check"}
  V2 --> DB["run as agent_ro<br/>read-only transaction · statement_timeout 3 s"]
  DB --> VW["views filter by app_current_customer()<br/>SECURITY DEFINER checks the signed scope"]
  VW --> RLS["row-level security on base tables"]
```

An unsigned or forged `SET app.customer_id` sees nothing: the scope only counts when its
signature matches a secret that `agent_ro` cannot read.

## Degradation ladder

| Level | When | What the rep sees |
| --- | --- | --- |
| 0 | normal | generated answer with citations |
| 1 | primary model failed, backup answered | answer, marked "backup model" |
| 2 | no answer model, or validation failed twice | the sources and billing table, no generated text |
| 3 | level 2 and embeddings or SQL down | keyword-search passages and the account overview card |
| 4 | nothing usable (e.g. database down) | "Assist unavailable for this turn", the call continues |

Faults can be injected in demo mode from the debug drawer (`/api/admin/faults`):
`primary_model_down`, `all_models_down`, `embedding_down`, `sql_error`.

## Observability

- One OpenTelemetry trace per suggestion: `suggestion` → `plan`, `retrieve` → `embed`,
  `sql` → `sql.generate` / `sql.execute`, `generate`, `validate`. Exported to the `spans`
  table (and console or Cloud Trace by setting).
- `llm_calls`: every model call with model, prompt version, redacted input and output,
  tokens, latency, retries, error and retrieved chunks.
- `audits`: every SQL execution and every blocked query, with rep, customer and trace.
- `GET /api/suggestions/{id}/trace` and the trace page `#/trace/<id>`; `GET /api/metrics`
  for p50/p95 latency, error, degradation and acceptance rates, tokens and estimated cost.
