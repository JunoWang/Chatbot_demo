#!/usr/bin/env bash
# Deploy the backend to Cloud Run. Builds with Cloud Build, so no local Docker.
# Requires: gcloud CLI, `gcloud auth login`, and a project with billing enabled.
#   GCP_PROJECT=my-project infra/deploy.sh
set -euo pipefail

: "${GCP_PROJECT:?set GCP_PROJECT}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${SERVICE:-csagent-backend}"
REPO="${AR_REPO:-csagent}"
IMAGE="${REGION}-docker.pkg.dev/${GCP_PROJECT}/${REPO}/backend:$(git rev-parse --short HEAD)"

gcloud config set project "$GCP_PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com aiplatform.googleapis.com >/dev/null
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"

cd "$(dirname "$0")/.."
gcloud builds submit --config infra/cloudbuild.yaml --substitutions "_IMAGE=${IMAGE}" .

# Models run on Vertex AI with the service account's identity (no API key).
gcloud run deploy "$SERVICE" \
  --image "$IMAGE" --region "$REGION" \
  --concurrency 80 --min-instances 0 --max-instances 3 --timeout 300 \
  --allow-unauthenticated \
  --set-env-vars "VERTEXAI_PROJECT=${GCP_PROJECT},VERTEXAI_LOCATION=${REGION},\
MODEL_PLANNER=vertex_ai/gemini-3.5-flash-lite,MODEL_ANSWER=vertex_ai/gemini-3.5-flash,\
MODEL_SQL=vertex_ai/gemini-3.5-flash,MODEL_JUDGE=vertex_ai/gemini-3.5-flash,\
MODEL_EMBEDDING=vertex_ai/gemini-embedding-001"

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')
echo "Deployed: $URL"
curl -fsS "$URL/healthz" && echo
