#!/usr/bin/env bash
# Copy trained SAE checkpoints from the GCP Spot GPU VM back to your Mac, then STOP the VM.
# Usage:
#   ./scripts/gcp/fetch_and_stop.sh            # fetches from llm-lens-l4 and stops it
#   ./scripts/gcp/fetch_and_stop.sh --gpu a100 # fetches from llm-lens-a100 and stops it
#   ./scripts/gcp/fetch_and_stop.sh --keep-running
set -euo pipefail

PROJECT="${GCP_PROJECT:-shutong-app-minyaozhu}"
ZONE="${GCP_ZONE:-us-central1-a}"
GPU="l4"
STOP_VM=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --keep-running) STOP_VM=0; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

VM_NAME="llm-lens-$GPU"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$REPO_ROOT/backend/data/checkpoints/gcp_${GPU}"
mkdir -p "$DEST"

echo "==> Copying checkpoints from $VM_NAME -> $DEST ..."
gcloud compute scp --recurse --project="$PROJECT" --zone="$ZONE" --quiet \
  "$VM_NAME:~/llm-lens/backend/data/checkpoints/*" "$DEST/" || echo "No checkpoints found yet."

if [[ "$STOP_VM" -eq 1 ]]; then
  echo "==> Stopping VM $VM_NAME so GPU billing stops..."
  gcloud compute instances stop "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet
  echo "==> VM stopped. (Delete with: gcloud compute instances delete $VM_NAME --project=$PROJECT --zone=$ZONE)"
fi
