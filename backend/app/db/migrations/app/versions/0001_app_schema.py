"""App schema: knowledge base, conversations, suggestions, feedback, audit, evals, LLM calls."""

from alembic import op

revision = "0001"
down_revision = None

DIM = 768

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

-- ------------------------------------------------------------ knowledge base
CREATE TABLE documents (
    id              bigserial PRIMARY KEY,
    doc_id          text NOT NULL,              -- stable id from the file path
    version         int  NOT NULL,
    brand           text NOT NULL CHECK (brand IN ('boost', 'dish', 'all')),
    doc_type        text NOT NULL,
    title           text NOT NULL,
    source_path     text NOT NULL,
    effective_from  date NOT NULL,
    effective_to    date,
    content_hash    text NOT NULL,
    status          text NOT NULL CHECK (status IN ('active', 'superseded', 'retired')),
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (doc_id, version)
);
CREATE UNIQUE INDEX documents_one_active ON documents (doc_id) WHERE status = 'active';

CREATE TABLE chunks (
    chunk_id        text PRIMARY KEY,           -- <doc_id>@v<version>#<n>
    document_id     bigint NOT NULL REFERENCES documents ON DELETE CASCADE,
    doc_id          text NOT NULL,
    doc_version     int  NOT NULL,
    brand           text NOT NULL,
    doc_type        text NOT NULL,
    title           text NOT NULL,
    section_path    text NOT NULL,
    kind            text NOT NULL CHECK (kind IN ('parent', 'child', 'whole')),
    parent_chunk_id text REFERENCES chunks (chunk_id),
    seq             int  NOT NULL,
    text            text NOT NULL,
    context_text    text NOT NULL,              -- "brand · title · section" prefix + text
    token_count     int  NOT NULL,
    content_hash    text NOT NULL,
    embedding       vector({DIM}),              -- NULL for parent chunks (not searched)
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', context_text)) STORED,
    effective_from  date NOT NULL,
    effective_to    date,
    status          text NOT NULL CHECK (status IN ('active', 'superseded', 'retired'))
);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX chunks_filter ON chunks (brand, status);
CREATE INDEX chunks_hash ON chunks (content_hash);

-- ------------------------------------------------------------ conversations
CREATE TABLE conversations (
    conversation_id text PRIMARY KEY,
    customer_id     text NOT NULL,
    brand           text NOT NULL,
    rep_id          text NOT NULL,
    status          text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'ended')),
    started_at      timestamptz NOT NULL DEFAULT now(),
    ended_at        timestamptz,
    rolling_summary text NOT NULL DEFAULT '',
    summary         jsonb,                      -- post-call summary
    summary_text    text,
    summary_embedding vector({DIM})
);
CREATE INDEX conversations_summary_hnsw ON conversations
    USING hnsw (summary_embedding vector_cosine_ops);

CREATE TABLE messages (
    conversation_id text NOT NULL REFERENCES conversations,
    seq             int  NOT NULL,
    speaker         text NOT NULL CHECK (speaker IN ('customer', 'rep', 'system')),
    text            text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    PRIMARY KEY (conversation_id, seq)
);
CREATE INDEX messages_tsv_gin ON messages USING gin (tsv);

CREATE TABLE suggestions (
    suggestion_id   text PRIMARY KEY,
    conversation_id text NOT NULL REFERENCES conversations,
    trigger_seq     int,
    trace_id        text,
    route           text,
    intent          text,
    answer          text,
    citations       jsonb NOT NULL DEFAULT '[]',
    sql_result      jsonb,
    confidence      text,
    validation      jsonb NOT NULL DEFAULT '{{}}',
    degradation_level int NOT NULL DEFAULT 0,
    status          text NOT NULL DEFAULT 'done',
    steps           jsonb NOT NULL DEFAULT '[]', -- per-step latency / tokens
    model_version   text,
    prompt_version  text,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON suggestions (conversation_id);

CREATE TABLE feedback (
    id              bigserial PRIMARY KEY,
    suggestion_id   text NOT NULL REFERENCES suggestions,
    rep_id          text NOT NULL,
    verdict         text NOT NULL CHECK (verdict IN ('accept', 'accept_edited', 'reject')),
    reason          text,
    edited_text     text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE sse_events (
    conversation_id text NOT NULL,
    event_id        bigint NOT NULL,
    event_type      text NOT NULL,
    data            jsonb NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (conversation_id, event_id)
);

-- ------------------------------------------------------------ audit / observability
CREATE TABLE audits (
    id              bigserial PRIMARY KEY,
    at              timestamptz NOT NULL DEFAULT now(),
    actor           text NOT NULL,              -- rep id
    customer_id     text,
    conversation_id text,
    trace_id        text,
    action          text NOT NULL,              -- sql.execute, sql.blocked, ...
    detail          jsonb NOT NULL DEFAULT '{{}}'
);

CREATE TABLE llm_calls (
    id              bigserial PRIMARY KEY,
    at              timestamptz NOT NULL DEFAULT now(),
    trace_id        text,
    suggestion_id   text,
    step            text NOT NULL,
    model           text NOT NULL,
    prompt_version  text,
    input_redacted  text,
    output_redacted text,
    prompt_tokens   int,
    completion_tokens int,
    latency_ms      int,
    retries         int NOT NULL DEFAULT 0,
    error           text,
    retrieved       jsonb
);
CREATE INDEX ON llm_calls (trace_id);
CREATE INDEX ON llm_calls (suggestion_id);

CREATE TABLE spans (
    trace_id        text NOT NULL,
    span_id         text NOT NULL,
    parent_span_id  text,
    name            text NOT NULL,
    start_at        timestamptz NOT NULL,
    duration_ms     double precision NOT NULL,
    attributes      jsonb NOT NULL DEFAULT '{{}}',
    status          text NOT NULL DEFAULT 'ok',
    PRIMARY KEY (trace_id, span_id)
);

-- ------------------------------------------------------------ evals / text-to-sql
CREATE TABLE sql_examples (
    id              serial PRIMARY KEY,
    question        text NOT NULL UNIQUE,
    sql             text NOT NULL,
    embedding       vector({DIM})
);

CREATE TABLE golden_cases (
    case_id         text PRIMARY KEY,
    category        text NOT NULL,
    split           text NOT NULL CHECK (split IN ('dev', 'test')),
    payload         jsonb NOT NULL
);
"""

DROP = """
DROP TABLE IF EXISTS golden_cases, sql_examples, spans, llm_calls, audits, sse_events,
    feedback, suggestions, messages, conversations, chunks, documents CASCADE;
"""


def upgrade() -> None:
    op.execute(SCHEMA)


def downgrade() -> None:
    op.execute(DROP)
