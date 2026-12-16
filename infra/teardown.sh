#!/usr/bin/env bash
# Stop paying for the deployed demo.
#   GCP_PROJECT=my-project infra/teardown.sh stop     # stop Cloud SQL (disk only, ~$2/month)
#   GCP_PROJECT=my-project infra/teardown.sh start    # start it again before a demo
#   GCP_PROJECT=my-project infra/teardown.sh delete   # delete service, job, database, image repo
set -euo pipefail
: "${GCP_PROJECT:?set GCP_PROJECT}"
REGION="${GCP_REGION:-us-central1}"; SERVICE="${SERVICE:-csagent}"
SQL_INSTANCE="${SQL_INSTANCE:-csagent-pg}"; REPO="${AR_REPO:-csagent}"
g() { command gcloud --project "$GCP_PROJECT" --quiet "$@"; }
case "${1:-}" in
  stop)  g sql instances patch "$SQL_INSTANCE" --activation-policy NEVER ;;
  start) g sql instances patch "$SQL_INSTANCE" --activation-policy ALWAYS ;;
  delete)
    g run services delete "$SERVICE" --region "$REGION" || true
    g run jobs delete "${SERVICE}-seed" --region "$REGION" || true
    g sql instances delete "$SQL_INSTANCE" || true
    g artifacts repositories delete "$REPO" --location "$REGION" || true
    echo "Secrets (csagent-*) and the csagent-run service account are kept; they cost nothing." ;;
  *) echo "usage: $0 stop|start|delete" >&2; exit 2 ;;
esac
