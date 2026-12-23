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

See [docs/GCP_SPOT_SETUP.md](docs/GCP_SPOT_SETUP.md) for `gcloud` Spot GPU setup and one-command helper scripts under `scripts/gcp/`.

## Tutorials, Interactive Diagrams & Research Scripts
- **Narrated video tutorials (1080p MP4):**
  - [docs/llm_lens_tutorial.mp4](docs/llm_lens_tutorial.mp4) — 5-minute walkthrough of Logit Lens, Track Token, SAE Features, Attention, and Steering
  - [docs/llm_lens_alignment_demo.mp4](docs/llm_lens_alignment_demo.mp4) — 2-minute demo inspecting `gemma-2-2b-it` refusal layers (`L14` vs. `L25`)
- **Interactive HTML diagrams** (`docs/diagrams/`):
  - [gemma2_architecture.html](docs/diagrams/gemma2_architecture.html) — Gemma-2-2B full model & block tensor dimensions
  - [sae_architecture.html](docs/diagrams/sae_architecture.html) — JumpReLU SAE structure & threshold slider
  - [sae_training.html](docs/diagrams/sae_training.html) — Animated 6-phase SAE training loop
  - [refusal_layers_3way.html](docs/diagrams/refusal_layers_3way.html) — 3-way normalized-depth refusal-layer comparison (`gemma-2-2b-it`, `Qwen2.5-3B-Instruct`, `Phi-3.5-mini-instruct`)
- **3-way refusal-layer scanner:** `cd backend && uv run python scripts/scan_refusal_layers.py` (results saved in [backend/data/refusal_scan_3way.json](backend/data/refusal_scan_3way.json))

## Notes
- TransformerLens v4: uses `TransformerBridge` with `enable_compatibility_mode(no_processing=True)` so residuals match the raw model Gemma Scope was trained on.
- Runs in float32 on Apple Silicon MPS by default (`LLM_LENS_DTYPE` to override).
