"""Store total latency per suggestion for the metrics endpoint."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    op.execute("ALTER TABLE suggestions ADD COLUMN total_ms double precision")
    op.execute("CREATE INDEX suggestions_created ON suggestions (created_at)")
    op.execute("CREATE INDEX llm_calls_at ON llm_calls (at)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS llm_calls_at")
    op.execute("DROP INDEX IF EXISTS suggestions_created")
    op.execute("ALTER TABLE suggestions DROP COLUMN total_ms")
