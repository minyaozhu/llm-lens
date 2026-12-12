# LLM Internal-State Explorer

Interactive local explorer for Gemma-2-2B internals: logit lens, Gemma Scope SAE features, attention, and feature steering. See [docs/SPEC.md](docs/SPEC.md).

## Backend setup

```bash
cd backend
uv sync
hf auth login                     # needs Gemma license accepted on HF
export HF_HUB_DISABLE_XET=1       # Xet downloads fail on some networks
uv run python scripts/sanity_check.py   # first run downloads ~10 GB model + ~7 GB SAEs
```

## Notes
- TransformerLens v4: uses `TransformerBridge` with `enable_compatibility_mode(no_processing=True)` so residuals match the raw model Gemma Scope was trained on.
- Runs in float32 on Apple Silicon MPS by default (`LLM_LENS_DTYPE` to override).
