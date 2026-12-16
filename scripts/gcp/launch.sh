#!/usr/bin/env bash
# Create (or start) a GCP Spot GPU VM for SAE training and sync backend/ code onto it.
# Usage:
#   ./scripts/gcp/launch.sh            # Spot NVIDIA L4 (~$0.25-$0.35/hr)
#   ./scripts/gcp/launch.sh --gpu a100 # Spot NVIDIA A100 80GB (~$1.10-$1.50/hr)
set -euo pipefail

PROJECT="${GCP_PROJECT:-shutong-app-minyaozhu}"
ZONE="${GCP_ZONE:-us-central1-a}"
GPU="l4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

case "$GPU" in
  l4)
    VM_NAME="llm-lens-l4"
    MACHINE="g2-standard-8"
    ACCEL="type=nvidia-l4,count=1"
    DISK="150GB"
    ;;
  a100)
    VM_NAME="llm-lens-a100"
    MACHINE="a2-ultragpu-1g"
    ACCEL="type=nvidia-a100-80gb,count=1"
    DISK="200GB"
    ;;
  *)
    echo "Supported --gpu values: l4, a100" >&2; exit 1 ;;
esac

echo "==> Project: $PROJECT | Zone: $ZONE | VM: $VM_NAME ($MACHINE + $GPU Spot)"

if gcloud compute instances describe "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet >/dev/null 2>&1; then
  STATUS=$(gcloud compute instances describe "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --format="value(status)")
  if [[ "$STATUS" != "RUNNING" ]]; then
    echo "==> Starting existing VM ($STATUS)..."
    gcloud compute instances start "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet
  else
    echo "==> VM is already RUNNING."
  fi
else
  echo "==> Creating Spot GPU VM..."
  gcloud compute instances create "$VM_NAME" \
    --project="$PROJECT" \
    --zone="$ZONE" \
    --machine-type="$MACHINE" \
    --accelerator="$ACCEL" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --maintenance-policy=TERMINATE \
    --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size="$DISK" \
    --boot-disk-type=pd-balanced \
    --metadata="install-nvidia-driver=True" \
    --quiet
fi

echo "==> Waiting for SSH..."
for i in $(seq 1 20); do
  if gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet --command="echo SSH_OK" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done

echo "==> Syncing backend/ code (excluding .venv & local caches)..."
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
tar -C "$REPO_ROOT" --exclude='backend/.venv' --exclude='backend/data' --exclude='**/__pycache__' -czf - backend \
  | gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet --command="mkdir -p ~/llm-lens && tar -xzf - -C ~/llm-lens"

echo "==> Installing uv & syncing Python deps on VM..."
gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet --command='
  set -e
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  cd ~/llm-lens/backend
  uv sync --quiet
  uv run python -c "import torch; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\")"
'

echo "==> Ready! Start training with: ./scripts/gcp/train.sh --gpu $GPU"
