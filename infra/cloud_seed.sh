#!/usr/bin/env sh
# Runs inside the Cloud Run Job (same image as the service): migrate both databases, load
# the synthetic billing data, ingest the policy docs, and index the SQL examples.
# Safe to re-run.
set -eu
cd /srv
alembic -c backend/app/db/alembic.ini -n billing upgrade head
alembic -c backend/app/db/alembic.ini -n app upgrade head
python -m app.db.seed
python -m app.ingestion.run data/docs/
python -m app.tools.sql_examples
echo "seed complete"
