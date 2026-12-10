#!/usr/bin/env bash
# From Cloud Shell, build this package and start one execution.
set -euo pipefail
cd "$(dirname "$0")"
project="${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
region="${REGION:-us-east4}"
repo="${REPO:?Set REPO to your Artifact Registry Docker repository name}"
job="${JOB_NAME:-my23-v5-ancestry-single-job}"
account="${RUNTIME_SA:?Set RUNTIME_SA to your runtime service account email}"
if [[ "$project" == project-name || "$account" == service-account || "$repo" == your-registry-repository ]]; then
  echo 'Replace the example PROJECT_ID, RUNTIME_SA and REPO values before deploying.' >&2
  exit 1
fi
if grep -Eq 'gs://(your-ref-bucket|your-data-bucket)(/|")' config.json; then
  echo 'Replace your-ref-bucket and your-data-bucket in config.json with your bucket names.' >&2
  exit 1
fi
tag="$(date -u +%Y%m%d-%H%M%S)-$$"
image="${region}-docker.pkg.dev/${project}/${repo}/ancestry-v5-single-job:${tag}"

# Upload only the enumerated package files, even if other files share this directory.
build_context="$(mktemp -d)"
trap 'rm -rf -- "$build_context"' EXIT
while IFS= read -r file; do
  install -D -m 0644 -- "$file" "$build_context/$file"
done < source_files.txt

gcloud builds submit "$build_context" --project="$project" --tag="$image" --timeout=3600s
gcloud run jobs deploy "$job" --project="$project" --region="$region" --image="$image" \
  --service-account="$account" --tasks=1 --parallelism=1 --cpu=8 --memory=32Gi \
  --task-timeout=24h --max-retries=0 --args=all --clear-env-vars --quiet
gcloud run jobs execute "$job" --project="$project" --region="$region" --async
