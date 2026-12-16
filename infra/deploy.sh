#!/usr/bin/env bash
# Deploy the whole demo to Google Cloud: Cloud Run (API + rep workstation, ADK engine),
# Cloud SQL Postgres 16 + pgvector, Vertex AI Gemini, Secret Manager, Cloud Trace.
# Builds with Cloud Build, so no local Docker. Re-runnable: existing resources are kept.
#
#   gcloud auth login
#   GCP_PROJECT=my-project infra/deploy.sh            # first run also seeds the database
#   GCP_PROJECT=my-project SEED=1 infra/deploy.sh     # re-seed later
#   GCP_PROJECT=my-project MIN_INSTANCES=1 infra/deploy.sh   # warm during a live demo
#
# Cost at rest (about $10-12/month): the db-f1-micro Cloud SQL instance and 10 GB of disk.
# Cloud Run scales to zero; Vertex calls are a few cents per demo. `infra/teardown.sh`
# stops the database or deletes everything.
set -euo pipefail

: "${GCP_PROJECT:?set GCP_PROJECT}"
REGION="${GCP_REGION:-us-central1}"
VERTEX_LOCATION="${VERTEX_LOCATION:-global}"  # Gemini 3.x models are served on the global endpoint
SERVICE="${SERVICE:-csagent}"
REPO="${AR_REPO:-csagent}"
SQL_INSTANCE="${SQL_INSTANCE:-csagent-pg}"
SQL_TIER="${SQL_TIER:-db-f1-micro}"
RUN_SA_NAME="${RUN_SA_NAME:-csagent-run}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
SEED="${SEED:-auto}"  # auto = only when the instance was created by this run

gcloud() { command gcloud --project "$GCP_PROJECT" --quiet "$@"; }
log() { printf '\n== %s\n' "$*"; }
secret_ensure() {  # name value-if-new
  gcloud secrets describe "$1" >/dev/null 2>&1 ||
    printf '%s' "$2" | gcloud secrets create "$1" --replication-policy automatic --data-file -
}
rand() { LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c "${1:-32}"; }

cd "$(dirname "$0")/.."
IMAGE="${REGION}-docker.pkg.dev/${GCP_PROJECT}/${REPO}/app:$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo -dirty)"
RUN_SA="${RUN_SA_NAME}@${GCP_PROJECT}.iam.gserviceaccount.com"

log "APIs"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com aiplatform.googleapis.com sqladmin.googleapis.com \
  secretmanager.googleapis.com cloudtrace.googleapis.com

log "Artifact Registry"
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"

log "Secrets"
secret_ensure csagent-db-password "$(rand 32)"
secret_ensure csagent-auth-secret "$(rand 48)"
secret_ensure csagent-scope-secret "$(rand 48)"
secret_ensure csagent-demo-password "$(rand 12)"

log "Cloud SQL ($SQL_INSTANCE, $SQL_TIER) - creating takes about 10 minutes the first time"
if ! gcloud sql instances describe "$SQL_INSTANCE" >/dev/null 2>&1; then
  gcloud sql instances create "$SQL_INSTANCE" --database-version POSTGRES_16 \
    --edition ENTERPRISE --tier "$SQL_TIER" --region "$REGION" \
    --storage-size 10 --storage-type SSD --no-storage-auto-increase --no-backup \
    --root-password "$(gcloud secrets versions access latest --secret csagent-db-password)"
  [ "$SEED" = auto ] && SEED=1
fi
[ "$SEED" = auto ] && SEED=0
for db in billing app; do
  gcloud sql databases describe "$db" --instance "$SQL_INSTANCE" >/dev/null 2>&1 ||
    gcloud sql databases create "$db" --instance "$SQL_INSTANCE"
done
SQL_CONN=$(gcloud sql instances describe "$SQL_INSTANCE" --format 'value(connectionName)')

log "Service account $RUN_SA"
gcloud iam service-accounts describe "$RUN_SA" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$RUN_SA_NAME" --display-name "Agent assist demo (Cloud Run)"
for role in roles/cloudsql.client roles/aiplatform.user roles/secretmanager.secretAccessor \
  roles/cloudtrace.agent; do
  gcloud projects add-iam-policy-binding "$GCP_PROJECT" --member "serviceAccount:$RUN_SA" \
    --role "$role" --condition None >/dev/null
done

log "Build $IMAGE"
gcloud builds submit --config infra/cloudbuild.yaml --substitutions "_IMAGE=${IMAGE}" .

# Shared by the service and the seed job. The postgres password comes from Secret Manager
# as PGPASSWORD (libpq reads it), so it never appears in a URL or the service config.
SOCK="host=/cloudsql/${SQL_CONN}"
ENV_VARS="^##^DATABASE_URL=postgresql://postgres@/postgres?${SOCK}\
##BILLING_DATABASE_URL=postgresql://postgres@/billing?${SOCK}\
##APP_DATABASE_URL=postgresql://postgres@/app?${SOCK}\
##VERTEXAI_PROJECT=${GCP_PROJECT}##VERTEXAI_LOCATION=${VERTEX_LOCATION}\
##MODEL_PLANNER=vertex_ai/gemini-3.5-flash-lite\
##MODEL_ANSWER=vertex_ai/gemini-3.5-flash-lite##MODEL_ANSWER_BACKUP=vertex_ai/gemini-3.5-flash\
##MODEL_SQL=vertex_ai/gemini-3.5-flash-lite##MODEL_SQL_BACKUP=vertex_ai/gemini-3.5-flash\
##MODEL_PLANNER_BACKUP=vertex_ai/gemini-3.5-flash##MODEL_JUDGE=vertex_ai/gemini-3.5-flash\
##MODEL_EMBEDDING=local/hash##LLM_REASONING_EFFORT=minimal\
##AGENT_ENGINE=adk##OTEL_EXPORTER=gcp"
SECRETS="PGPASSWORD=csagent-db-password:latest,AUTH_SECRET=csagent-auth-secret:latest,\
SCOPE_SECRET=csagent-scope-secret:latest,DEMO_PASSWORD=csagent-demo-password:latest"

if [ "$SEED" = 1 ]; then
  log "Seed job (migrate, billing data, docs, SQL examples)"
  gcloud run jobs deploy "${SERVICE}-seed" --image "$IMAGE" --region "$REGION" \
    --service-account "$RUN_SA" --set-cloudsql-instances "$SQL_CONN" \
    --command /srv/infra/cloud_seed.sh --task-timeout 1800 --max-retries 0 \
    --memory 2Gi --cpu 1 --set-env-vars "$ENV_VARS" --set-secrets "$SECRETS"
  gcloud run jobs execute "${SERVICE}-seed" --region "$REGION" --wait
fi

# One instance only: live conversations (the SSE event bus) are held in process memory.
# CPU stays allocated so a turn keeps running after its POST returns.
log "Cloud Run service $SERVICE"
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --service-account "$RUN_SA" --set-cloudsql-instances "$SQL_CONN" \
  --min-instances "$MIN_INSTANCES" --max-instances 1 --concurrency 80 \
  --cpu 1 --memory 1Gi --no-cpu-throttling --timeout 3600 \
  --allow-unauthenticated --set-env-vars "$ENV_VARS" --set-secrets "$SECRETS"

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')
# /healthz is reserved by the Cloud Run front end (paths ending in z), so check the page.
curl -fsS "$URL/" >/dev/null && echo "service ok"
cat <<EOF

Deployed: $URL
Sign in as rep1 with the password from:
  gcloud secrets versions access latest --secret csagent-demo-password --project $GCP_PROJECT
EOF
