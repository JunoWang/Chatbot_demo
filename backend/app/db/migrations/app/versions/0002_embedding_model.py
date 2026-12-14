"""Record which embedding model produced each vector, so switching models re-embeds."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute("ALTER TABLE chunks ADD COLUMN embedding_model text")
    op.execute("ALTER TABLE sql_examples ADD COLUMN embedding_model text")
    op.execute("ALTER TABLE conversations ADD COLUMN summary_embedding_model text")


def downgrade() -> None:
    op.execute("ALTER TABLE chunks DROP COLUMN embedding_model")
    op.execute("ALTER TABLE sql_examples DROP COLUMN embedding_model")
    op.execute("ALTER TABLE conversations DROP COLUMN summary_embedding_model")
