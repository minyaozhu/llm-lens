# LLM Internal-State Explorer

Interactive local explorer for Gemma-2-2B internals: logit lens, Gemma Scope SAE features, attention, and feature steering. See [docs/SPEC.md](docs/SPEC.md) (includes a glossary).

## Backend setup

```bash
cd backend
uv sync
hf auth login                     # needs Gemma license accepted on HF
export HF_HUB_DISABLE_XET=1       # Xet downloads fail on some networks
uv run python scripts/sanity_check.py   # first run downloads ~10 GB model + ~7 GB SAEs
uv run python scripts/fetch_labels.py   # Neuronpedia feature labels -> data/cache/labels (~21 MB, ~3 min)
```

## Run the app

```bash
# terminal 1 — API (loads the model on startup, ~5 s)
cd backend && uv run uvicorn app.main:app --port 8000
# terminal 2 — UI
cd frontend && npm install && npx vite
# open http://localhost:5173
```

Tests: `cd backend && uv run pytest`

## Train a custom SAE (Mac or GCP Spot GPU)

```bash
cd backend
uv run python scripts/train_sae.py --preset smoke      # ~1 min sanity test on Mac
uv run python scripts/train_sae.py --preset overnight  # 50M tokens, L12, 16k width on Mac
uv run python scripts/train_sae.py --preset gcp        # 500M tokens on GCP Spot GPU
```

See [docs/GCP_SPOT_SETUP.md](docs/GCP_SPOT_SETUP.md) for `gcloud` Spot GPU setup and checkpoint resumption.

## Notes
- TransformerLens v4: uses `TransformerBridge` with `enable_compatibility_mode(no_processing=True)` so residuals match the raw model Gemma Scope was trained on.
- Runs in float32 on Apple Silicon MPS by default (`LLM_LENS_DTYPE` to override).
