# Training SAEs (or Hosting LLM Lens) on a GCP Spot GPU

Use your **\$300 GCP Free Trial credits** (or GCP Research Credits) to train custom SAEs 5×–25× faster than on a laptop.

---

## 1. One-time GCP account & quota setup

1. **Upgrade your billing account** from *Free Trial* to a paid account in the GCP Console (you keep your remaining \$300 credit and it is spent before your card is charged).
2. **Set a Billing Budget Alert** at \$50 / \$150 / \$250 so you never get surprised.
3. **Request GPU quota** under **IAM & Admin → Quotas & System Limits**:
   - Filter by `NVIDIA_L4_GPUS` (for `g2-standard-8`) or `NVIDIA_A100_80GB_GPUS` (for `a2-ultragpu-1g`), plus `GPUS_ALL_REGIONS`, and request a limit of `1` in your chosen region (e.g., `us-central1` or `us-east4`).
4. Install and log in to the Google Cloud CLI on your Mac:
   ```bash
   brew install --cask google-cloud-sdk
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   ```

---

## 2. Spin up a cost-optimized Spot GPU VM

Spot VMs are **60–91% cheaper** than on-demand, and `train_sae.py` saves checkpoints so you can resume if preempted.

### Option A: NVIDIA L4 24 GB (~$\$0.25$–$\$0.35$/hr Spot — best value)
```bash
gcloud compute instances create llm-lens-l4 \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB \
  --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True"
```

### Option B: NVIDIA A100 80 GB (~$\$1.10$–$\$1.50$/hr Spot — ~4× faster, 4B tokens in ~22 hrs)
```bash
gcloud compute instances create llm-lens-a100 \
  --zone=us-central1-a \
  --machine-type=a2-ultragpu-1g \
  --accelerator=type=nvidia-a100-80gb,count=1 \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True"
```

---

## 3. Set up the repo and start SAE training on the VM

SSH into the VM:
```bash
gcloud compute ssh llm-lens-l4 --zone=us-central1-a
```

Inside the VM:
```bash
# 1. Install uv and sync backend dependencies
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Copy or clone your repo (e.g. via git clone or gcloud compute scp)
cd ~/llm-lens/backend
uv sync

# 2. Authenticate with HuggingFace (for gated Gemma-2-2B)
uv run hf auth login

# 3. Verify GPU is visible
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Run training inside tmux so it survives SSH disconnects
tmux new -s sae
uv run python scripts/train_sae.py --preset gcp --layer 12 --tokens 500000000
# Detach anytime with: Ctrl+B then D
# Reattach later with: tmux attach -t sae
```

If a Spot VM gets preempted, restart it and resume from the latest saved checkpoint:
```bash
gcloud compute instances start llm-lens-l4 --zone=us-central1-a
# Then inside the VM:
uv run python scripts/train_sae.py --preset gcp --layer 12 --resume data/checkpoints/<run_dir>/<checkpoint>
```

---

## 4. Download your trained SAE & stop the VM

Copy the trained checkpoint back to your Mac:
```bash
gcloud compute scp --recurse --zone=us-central1-a \
  llm-lens-l4:~/llm-lens/backend/data/checkpoints/ ./backend/data/checkpoints/
```

**Always stop (or delete) the VM when finished** so you stop paying for GPU hours:
```bash
gcloud compute instances stop llm-lens-l4 --zone=us-central1-a
# Or delete completely (disk charges stop too):
gcloud compute instances delete llm-lens-l4 --zone=us-central1-a
```

---

## 5. Optional: Host LLM Lens backend on the GCP GPU VM

If you want to run the LLM Lens FastAPI server on the VM and browse it from your Mac:
```bash
# Forward local port 8000 -> VM port 8000 over SSH (no public firewall port needed)
gcloud compute ssh llm-lens-l4 --zone=us-central1-a -- -L 8000:127.0.0.1:8000
# On the VM:
cd ~/llm-lens/backend && LLM_LENS_DTYPE=bfloat16 uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
# On your Mac:
cd frontend && npx vite
# Open http://localhost:5173
```
