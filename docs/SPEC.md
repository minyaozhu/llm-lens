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
| 6 | Interp libs | TransformerLens v4 `TransformerBridge` (no weight processing) + SAELens; SAEs applied to cached activations (`HookedSAETransformer` was removed in TL v4) |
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
- Per-head stats: % on `<bos>`, % on previous token, top attended token.
- "Rescale colours ignoring `<bos>`" toggle (on by default) so attention sinks don't wash out the colours.
- Click a head → full T×T heatmap in a modal `<dialog>` (canvas, hover readout, selected query row outlined). Local/global layer shown as a badge.

### Steering
- Collapsible bottom drawer holding features queued via **+** in the SAE tab, each with a ± relative strength slider (`-2×` to `+2×`, default `+0.5×`) and reset/remove controls.
- Strength is a multiple of that layer's mean residual-stream norm (excluding `<bos>`) on the current prompt, since norms grow from ~70 at L0 to ~600 at L24.
- Adds `abs_strength × unit_norm(W_dec[feature])` at the feature's layer for all non-`<bos>` positions during greedy generation.
- Shows baseline and steered outputs side by side, plus applied absolute strengths.
- Includes the `base` / `-it` (chat template) model toggle with SAE fidelity warnings, and **Export JSON** for the active run.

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

## Glossary

Terms used in the app, this spec, and the code.

### Model basics

| Term | Meaning |
|---|---|
| **Token** | The unit the model reads and writes: a word, word-piece, or symbol. ` Paris` (with a leading space) and `Paris` are *different* tokens. The app shows a leading space as `·` and a newline as `⏎`. |
| **`<bos>`** | "Beginning of sequence": a special token added at position 0. Its internal activations are huge and unusual, so SAE features and highlights there aren't meaningful. |
| **Position (pos)** | Index of a token in the text (0 = `<bos>`). One heatmap column = one position. |
| **Layer (L0–L25)** | Gemma-2-2B has 26 transformer blocks stacked in order. Each one reads the residual stream, computes attention and an MLP, and adds the result back. L0 is closest to the input, L25 is the last. |
| **Residual stream** | The running 2,304-dimensional vector for each token that every layer reads from and adds to. It's the model's "working memory", and the main thing this app visualizes (`blocks.L.hook_resid_post`). |
| **d_model** | Width of the residual stream: 2,304 for Gemma-2-2B. |
| **Logits / probability** | Before predicting the next token, the model gives a score (logit) to each of its ~256k vocabulary tokens. Softmax turns these scores into probabilities that sum to 100%. |
| **Unembedding (`lm_head`)** | The final matrix that turns a residual vector into logits. |
| **RMSNorm (final norm)** | Normalization applied just before unembedding. The logit lens applies it too, so intermediate layers are read the same way as the last one. |
| **Logit soft-capping** | Gemma-2 squashes logits with `30·tanh(x/30)` so no score exceeds ±30. We apply it too, so the L25 lens matches the real output exactly. |
| **Base vs. instruction-tuned (`-it`)** | `gemma-2-2b` is the base model: it continues text. `gemma-2-2b-it` is fine-tuned to follow chat instructions. Gemma Scope SAEs were trained on the base model. |
| **Greedy generation** | When "Generate N tokens" is set, the model repeatedly picks its single most likely next token. Generated tokens appear with dashed borders and green input text. |

### Logit lens (heatmap)

| Term | Meaning |
|---|---|
| **Logit lens** | Run the final norm and unembedding on the residual stream at *every* layer, not just the last. This shows what the model "would predict" if it stopped at that layer. |
| **Cell** | One (layer, position) pair. Its text is the top-1 lens prediction, and its colour is that prediction's probability (purple ≈ 0%, yellow ≈ 100%). |
| **"next" row** | The token that actually comes next in the text, for comparison with the predictions. |
| **Top-5** | The five most likely tokens at a cell, shown in the strip below the grid and in the Prediction tab. |
| **Track token** | Recolours the whole grid by one chosen token's probability (or rank) at every cell. Useful for watching an answer "emerge" across layers. |
| **Rank** | A token's position in the sorted prediction list: #1 = most likely. Rank mode uses a log scale, so #1 is bright and #10,000+ is dark. |
| **Entropy (nats)** | How spread out the prediction is. Near 0 means confident; higher means uncertain. The maximum for this vocabulary is ≈ 12.5 nats. |

### Sparse autoencoders (SAE features tab)

| Term | Meaning |
|---|---|
| **SAE (sparse autoencoder)** | A small network trained to rewrite a residual vector as a *sparse* sum of "feature" directions, so that only a few features are on at a time. This makes the residual stream readable. |
| **Feature** | One learned direction in residual space, which ideally corresponds to one human-understandable concept (e.g. *the word "of"*). It's identified by layer + index, e.g. `L12 #7085`. |
| **Activation** | How strongly a feature is "on" at a token (0 = off). Bars in the list are scaled to the strongest feature at that cell. |
| **Encoder / decoder** | The encoder maps residual → feature activations; the decoder maps activations → reconstructed residual. Each feature's decoder vector (`W_dec[id]`) is its direction, which steering uses. |
| **d_sae / width (16k)** | Number of features in the SAE: 16,384 per layer here. Wider SAEs (65k, 1M) split concepts more finely. |
| **L0** | Number of features active at a token: typically ~60–140 of 16,384. |
| **Reconstruction cosine** | Cosine similarity between the real residual and the SAE's reconstruction (1.0 = same direction). |
| **Relative error** | Squared reconstruction error divided by the residual's squared size. Lower is better. |
| **Variance explained** | Share of the residual stream's variation (across this run's tokens, excluding `<bos>`) that the SAE reconstructs. ~0.7–0.95 here. Lower values mean the features tell less of the story. |
| **Gemma Scope** | Google DeepMind's open suite of SAEs for Gemma-2. We use the residual-stream, 16k-width set for all 26 layers. |
| **Canonical** | The Gemma Scope SAE chosen per layer with a typical sparsity (average L0 ≈ 100), from several trained variants. |
| **Neuronpedia** | Public website for exploring SAE features. The ↗ link opens a feature's page there, with top-activating examples. |
| **Auto-interp label** | A feature's text description, generated by an LLM that read the feature's top-activating examples. Labels are helpful hints, not ground truth. |
| **Feature highlight** | Clicking a feature colours every token of the prompt by that feature's activation (orange). Colours are scaled against real tokens, excluding `<bos>`. |

### Attention (Attention tab)

| Term | Meaning |
|---|---|
| **Attention head** | One of 8 parallel units per layer. Each one decides which earlier tokens the current token should pull information from. |
| **Attention pattern** | For a given head, the weights from each token to every earlier token. Each row sums to 1 (`blocks.L.attn.hook_pattern`). |
| **Local vs. global layers** | Gemma-2 alternates: even layers use *local* (sliding-window, 4,096-token) attention and odd layers use *global* attention. Global layers' labels are brighter in the heatmap. |
| **Induction head** | A head that spots a repeated pattern ("A B … A") and predicts what followed before ("B"). The "Induction" example prompt triggers these: e.g. L6 H2 puts ~96% of its attention on the token after earlier occurrences (visible as an off-diagonal stripe in its T×T matrix). |
| **Attention sink** | Heads often park most of their attention on `<bos>` when there's nothing useful to attend to. The "rescale ignoring `<bos>`" toggle hides this so the rest of the pattern is visible. |
| **Previous-token head** | A head that mostly attends to the token right before the current one (the "prev %" stat). It's a building block of induction circuits. |

### Steering (Steering drawer)

| Term | Meaning |
|---|---|
| **Feature steering** | Adding `strength × decoder direction` of chosen features to the residual stream (at all non-`<bos>` positions) during generation, to push the model toward or away from a concept. |
| **Relative strength (`×`)** | Multiple of the layer's mean residual-stream norm on the current prompt. Norms grow ~70 → ~600 across layers, so relative strength behaves consistently across layers (≈ `0.3×–1×` steers cleanly; `2×+` breaks fluency). Positive boosts, negative suppresses. |
| **Steering drawer** | Collapsible panel at the bottom of the app with sliders for features queued via **+** in the SAE tab, generating baseline vs. steered outputs side by side. |
| **Chat template (`-it`)** | Wraps the prompt in `<start_of_turn>user … <end_of_turn><start_of_turn>model` for `gemma-2-2b-it`. Gemma Scope SAEs still run on it, with a fidelity warning. |

### Tooling

| Term | Meaning |
|---|---|
| **TransformerLens** | Library for interpretability research on transformers. v4 replaced `HookedTransformer` with `TransformerBridge`. |
| **TransformerBridge** | Wraps the HuggingFace model and exposes named **hooks**. We use it with `no_processing=True`, so activations match the raw model that Gemma Scope was trained on. |
| **Hook / hook point** | A named spot inside the model where activations can be read or edited, e.g. `blocks.12.hook_resid_post`. |
| **Activation cache** | Activations saved during one forward pass. Each **run** stores its residual stream and attention patterns server-side, so clicking around never re-runs the model. |
| **Run / run_id** | One analyzed text (prompt + generation). The server keeps the last 4 runs in memory. |
| **SAELens** | Library for loading and training SAEs, used to load Gemma Scope. |
| **MPS** | Apple's Metal GPU backend for PyTorch. Can't be used by two threads at once, so all GPU work goes through one lock. |
| **fp32 / bf16** | 32-bit vs. 16-bit floating-point numbers. We run in fp32 for accuracy, which fits easily in 48 GB. |
