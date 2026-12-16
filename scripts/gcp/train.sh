#!/usr/bin/env bash
# Launch SAE training inside a persistent tmux session on the GCP Spot GPU VM.
# Automatically forwards your local ~/.cache/huggingface/token (never printed or committed).
#
# Usage:
#   ./scripts/gcp/train.sh                             # L4, 500M tokens, L12, BatchTopK k=100
#   ./scripts/gcp/train.sh --gpu a100 --max-minutes 90 --tokens 50000000 --layer 12
set -euo pipefail

PROJECT="${GCP_PROJECT:-shutong-app-minyaozhu}"
ZONE="${GCP_ZONE:-us-central1-a}"
GPU="l4"
MAX_MINUTES="90"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

VM_NAME="llm-lens-$GPU"
HF_TOKEN_FILE="${HOME}/.cache/huggingface/token"

if [[ -f "$HF_TOKEN_FILE" ]]; then
  echo "==> Syncing HuggingFace token to VM (~/.cache/huggingface/token, chmod 600)..."
  gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet \
    --command="mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token" \
    < "$HF_TOKEN_FILE"
else
  echo "WARNING: $HF_TOKEN_FILE not found; make sure hf auth login was run on the VM." >&2
fi

ARGS_STR="${EXTRA_ARGS[*]:-}"
echo "==> Arming hard auto-shutdown ceiling (${MAX_MINUTES} min) & starting tmux session 'sae' on $VM_NAME..."
gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet --command="
  export PATH=\"\$HOME/.local/bin:\$PATH\"
  sudo shutdown -c 2>/dev/null || true
  sudo shutdown -h +${MAX_MINUTES} 'Hard spending-cap auto-shutdown'
  tmux kill-session -t sae 2>/dev/null || true
  tmux new-session -d -s sae \"cd ~/llm-lens/backend && uv run python scripts/train_sae.py --preset gcp $ARGS_STR 2>&1 | tee ~/sae_train.log; echo 'TRAINING_DONE' >> ~/sae_train.log; sudo shutdown -c 2>/dev/null || true; sudo shutdown -h +5 'Training finished - auto-shutdown in 5 min'; sleep 600\"
  echo 'Started! Hard ceiling: ${MAX_MINUTES} min (auto-shuts down 5 min after training finishes).'
  echo 'Attach: gcloud compute ssh $VM_NAME --project=$PROJECT --zone=$ZONE -- -t tmux attach -t sae'
  echo 'Logs:   gcloud compute ssh $VM_NAME --project=$PROJECT --zone=$ZONE --command=\"tail -n 30 ~/sae_train.log\"'
"
