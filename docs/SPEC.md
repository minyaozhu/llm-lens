# LLM Internal-State Explorer — Design Spec (v1)

Interactive local tool to visualize what **Gemma-2-2B** is "thinking": logit lens, SAE features, attention, and feature steering — all in one linked dashboard.

## Decisions (from grill-me session)

| # | Topic | Decision |
|---|---|---|
| 1 | Goal | Interactive exploration tool / demo |
| 2 | v1 views | Logit lens, SAE features, Attention, Feature steering |
| 3 | Model | `gemma-2-2b` (base) default; toggle to `gemma-2-2b-it` (chat template, fidelity warning) |
| 4 | Compute | Local Mac (M4 Pro, 48 GB, MPS); later move backend to GCP Spot GPU VM |
| 5 | Stack | FastAPI (Python, `uv`) + React/Vite/TypeScript (D3/canvas) |
| 6 | Interp libs | TransformerLens + SAELens (`HookedSAETransformer`) |
| 7 | SAEs | Gemma Scope residual stream, all 26 layers, 16k width, canonical L0 (~8 GB) |
| 8 | Feature labels | One-time bulk download of Neuronpedia auto-interp explanations → local cache; link out to Neuronpedia |
| 9 | Input | Prompt → optional generate N tokens → single cached forward pass over full text |
| 10 | Max length | 256 tokens |
| 11 | Data flow | Server-side activation cache keyed by `run_id`; logit-lens grid sent up front; attention/SAE per layer fetched lazily |
| 12 | Persistence | In-memory (last few runs) + JSON export + preset example prompts |
| 13 | Build | Vertical slices, git commit per slice, tracked in Work Plan |

## Layout

```mermaid
flowchart TD
    P["Prompt bar: text, generate N, base/it toggle, presets"] --> LL["Logit-lens heatmap (layers x tokens) — central map"]
    LL -- "click cell = select (token, layer)" --> SB["Right sidebar tabs"]
    SB --> SAE["SAE features tab"]
    SB --> ATT["Attention tab"]
    SAE -- "+ steer" --> ST["Steering drawer (bottom)"]
    ST --> OUT["Baseline vs steered output, side by side"]
```

### Logit lens
- Residual stream at each layer → final RMSNorm → unembed → **logit soft-cap** (so final layer = real output).
- Cell: top-1 token, colored by probability; hover = top-5.
- **Track token** box: recolor grid by a chosen token's probability / rank.

### SAE features tab (selected token + layer)
- Top-20 active features: label, activation bar, Neuronpedia link, ➕ steer.
- Click feature → highlight full text by that feature's per-token activation.
- Footer: SAE reconstruction quality (variance explained / cosine), warning in `-it` mode.

### Attention tab (selected token + layer)
- 8 rows (one per head): text highlighted by attention weight from the selected token.
- Click a head → full T×T heatmap. Note local/global alternating layers.

### Steering
- Features added from SAE tab, each with ± strength slider.
- Add `strength × decoder_direction` to residual stream at the feature's layer for all positions during generation.
- Show baseline and steered generations side by side.

## Backend API (sketch)

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/runs` `{prompt, gen_tokens, model}` | `run_id`, tokens, logit-lens grid (top-5 per cell) |
| GET | `/runs/{id}/track?token=` | prob + rank grid for a token |
| GET | `/runs/{id}/sae?layer=&pos=` | top-20 features + recon stats |
| GET | `/runs/{id}/sae/feature?layer=&id=` | per-token activations of one feature |
| GET | `/runs/{id}/attention?layer=&pos=` | 8 × T attention rows |
| GET | `/runs/{id}/attention/head?layer=&head=` | T × T matrix |
| POST | `/steer` `{prompt, features:[{layer,id,strength}], gen_tokens}` | baseline + steered text |
| GET | `/runs/{id}/export` | JSON dump |

## Build slices

1. **Env & loading** — `uv` project, HF auth (accept Gemma license, `hf auth login`), load model + 26 SAEs on MPS, sanity check.
2. **Logit lens end-to-end** — `/runs` + heatmap + hover + track token.
3. **SAE tab** — Neuronpedia label cache, top features, feature highlight, recon footer.
4. **Attention tab** — head rows + T×T modal.
5. **Steering** — drawer, sliders, side-by-side generation.

## Open risks
- **MPS quirks**: Gemma-2 in bf16 on MPS may need fp32 or fp16 fallback; verify numerics in slice 1.
- **Neuronpedia bulk export** format/availability — fallback to on-demand API with caching.
- **`-it` toggle** doubles RAM if both models resident (~10 GB) — fine on 48 GB; swap on demand if needed.
- **HF gated access** — user must accept license on both model pages before slice 1.
