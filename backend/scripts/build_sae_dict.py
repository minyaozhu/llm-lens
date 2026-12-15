"""Build a Neuronpedia-style lookup dictionary for a custom trained SAE (100% local).

Stage 1a (corpus scan): runs N tokens through frozen Gemma-2-2B + your SAE and records
the top-activating text snippets and tokens for each feature (0..d_sae-1).
Stage 1b (auto-interp): uses local gemma-2-2b-it to summarize the top snippets into a
short English concept description for the top K features (and token-summary fallbacks
for all other active features).

Run from backend/:
  uv run python scripts/build_sae_dict.py \
    --ckpt data/checkpoints/test_1m_sparse/d235763c/final_1000448 \
    --layer 12 --scan-tokens 200000 --llm-labels 50
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import heapq
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import load_dataset
from sae_lens import SAE, TrainingSAE

from app.model import load_model, resid_hook


def load_any_sae(ckpt: str, device: str):
    try:
        return SAE.load_from_disk(ckpt, device=device)
    except KeyError:
        return TrainingSAE.load_from_disk(ckpt, device=device)


def format_snippet(tokenizer, seq_ids: list[int], pos: int, act: float, window: int = 8) -> dict:
    lo = max(1, pos - window)
    hi = min(len(seq_ids), pos + window + 1)
    before = tokenizer.decode(seq_ids[lo:pos])
    tok = tokenizer.decode([seq_ids[pos]])
    after = tokenizer.decode(seq_ids[pos + 1 : hi])
    return {
        "act": round(act, 2),
        "token": tok,
        "text": f"{before}<<{tok}>>{after}".replace("\n", " "),
    }


@torch.no_grad()
def scan_corpus(
    model,
    sae,
    layer: int,
    dataset_path: str,
    scan_tokens: int,
    ctx: int = 128,
    batch_size: int = 8,
    top_examples: int = 5,
    probe_prompts: list[str] | None = None,
) -> tuple[dict[int, list[dict]], dict[int, int], set[int]]:
    """Collect top-activating snippets for every feature across `scan_tokens`."""
    tok = model.tokenizer
    hook = resid_hook(layer)
    d_sae = int(sae.cfg.d_sae)

    # Min-heaps per feature: list of (act, counter, snippet_dict)
    heaps: list[list[tuple[float, int, dict]]] = [[] for _ in range(d_sae)]
    fire_counts: Counter[int] = Counter()
    probe_features: set[int] = set()
    tie = 0

    def process_batch(seqs: list[list[int]], is_probe: bool = False) -> int:
        nonlocal tie
        if not seqs:
            return 0
        max_len = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id or 0
        padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
        t = torch.tensor(padded, dtype=torch.long, device=model.device)
        _, cache = model.bridge.run_with_cache(t, names_filter=lambda n: n == hook)
        resid = cache[hook]  # [B, T, d_model]
        feats = sae.encode(resid)  # [B, T, d_sae]
        # Ignore <bos> (pos 0) and padding
        tokens_seen = 0
        for b, seq in enumerate(seqs):
            L = len(seq)
            tokens_seen += L - 1
            fb = feats[b, 1:L]  # [L-1, d_sae]
            # Extract all nonzero (pos_offset, feat_id) entries on CPU
            nz = (fb > 0).nonzero(as_tuple=False)
            if nz.numel() == 0:
                continue
            vals = fb[nz[:, 0], nz[:, 1]].cpu().tolist()
            coords = nz.cpu().tolist()
            for (p_off, fid), val in zip(coords, vals):
                if is_probe:
                    probe_features.add(fid)
                    continue
                fire_counts[fid] += 1
                h = heaps[fid]
                if len(h) < top_examples or val > h[0][0]:
                    snip = format_snippet(tok, seq, p_off + 1, val)
                    tie += 1
                    if len(h) < top_examples:
                        heapq.heappush(h, (val, tie, snip))
                    else:
                        heapq.heapreplace(h, (val, tie, snip))
        return tokens_seen

    # 1. Record which features fire on probe prompts (so we prioritize labeling them!)
    if probe_prompts:
        probe_seqs = [model.encode(p)[0].tolist() for p in probe_prompts]
        process_batch(probe_seqs, is_probe=True)

    # 2. Stream corpus and fill heaps
    ds = load_dataset(dataset_path, split="train", streaming=True)
    bos = tok.bos_token_id
    buf: list[list[int]] = []
    seen = 0
    t0 = time.time()
    for row in ds:
        text = row.get("text") or ""
        if not text.strip():
            continue
        ids = tok.encode(text, add_special_tokens=False)
        for i in range(0, len(ids), ctx - 1):
            chunk = [bos] + ids[i : i + ctx - 1]
            if len(chunk) < 16:
                continue
            buf.append(chunk)
            if len(buf) == batch_size:
                seen += process_batch(buf)
                buf = []
                if seen % 50_000 < batch_size * ctx:
                    print(f"  scanned {seen:,}/{scan_tokens:,} tokens ({seen / max(1e-3, time.time() - t0):.0f} tok/s)", flush=True)
                if seen >= scan_tokens:
                    break
        if seen >= scan_tokens:
            break
    if buf and seen < scan_tokens:
        seen += process_batch(buf)

    examples = {
        fid: [item[2] for item in sorted(h, key=lambda x: x[0], reverse=True)]
        for fid, h in enumerate(heaps)
        if h
    }
    print(f"Scan complete: {seen:,} tokens -> {len(examples):,}/{d_sae:,} features fired at least once.", flush=True)
    return examples, dict(fire_counts), probe_features


@torch.no_grad()
def label_with_local_llm(examples: dict[int, list[dict]], feature_ids: list[int]) -> dict[int, str]:
    """Use local gemma-2-2b-it to write a concise 1-phrase label per feature."""
    chat_model = load_model("it")
    tok = chat_model.tokenizer
    labels: dict[int, str] = {}
    t0 = time.time()
    for idx, fid in enumerate(feature_ids, 1):
        snips = examples.get(fid)
        if not snips:
            continue
        lines = "\n".join(f"- (act {s['act']}) {s['text']}" for s in snips[:5])
        prompt = (
            "You are labeling a neural network feature. Below are text snippets where the feature "
            "fired most strongly on the <<highlighted>> token.\n"
            f"{lines}\n\n"
            "Write ONE concise phrase (4 to 10 words, no quotes, no preamble) describing what triggers this feature:"
        )
        inp = chat_model.encode(prompt, chat=True)
        out = chat_model.bridge.generate(inp, max_new_tokens=20, do_sample=False, verbose=False)
        gen = tok.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        # Keep first clean line
        clean = gen.splitlines()[0].strip(" .\"'*-:")
        labels[fid] = clean
        if idx % 10 == 0 or idx == len(feature_ids):
            print(f"  labeled {idx}/{len(feature_ids)} features ({time.time() - t0:.1f}s)", flush=True)
    return labels


def token_fallback_label(snips: list[dict]) -> str:
    toks = []
    for s in snips:
        t = s["token"].strip() or repr(s["token"])
        if t not in toks:
            toks.append(t)
    return "fires on: " + ", ".join(repr(t) for t in toks[:4])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to trained SAE checkpoint directory")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--dataset", default="NeelNanda/pile-10k")
    ap.add_argument("--scan-tokens", type=int, default=200_000)
    ap.add_argument("--llm-labels", type=int, default=50, help="Number of features to label with local gemma-2-2b-it")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to checkpoint parent)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    base = load_model("base")
    sae = load_any_sae(args.ckpt, device=base.device)

    probes = ["The Eiffel Tower is in the city of", "My favorite thing to do on the weekend is"]
    examples, counts, probe_fids = scan_corpus(
        base, sae, args.layer, args.dataset, args.scan_tokens, probe_prompts=probes
    )

    # Free base model before loading -it model to keep RAM tidy
    del base, sae
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Choose which features get full LLM auto-interp labels:
    # Prioritize features that fired on our probe prompts (sorted by frequency), then top overall.
    ranked = sorted(examples.keys(), key=lambda f: (f in probe_fids, counts.get(f, 0)), reverse=True)
    to_label = ranked[: args.llm_labels]
    print(f"Generating local auto-interp labels for {len(to_label)} features via gemma-2-2b-it...", flush=True)
    llm_labels = label_with_local_llm(examples, to_label) if to_label else {}

    # Build final lookup dictionary: LLM label where generated, token-summary fallback for all other active features
    full_dict = {}
    for fid in sorted(examples.keys()):
        if fid in llm_labels and llm_labels[fid]:
            full_dict[str(fid)] = llm_labels[fid]
        else:
            full_dict[str(fid)] = token_fallback_label(examples[fid])

    labels_path = out_dir / "labels.json"
    examples_path = out_dir / "feature_examples.json"
    labels_path.write_text(json.dumps(full_dict, ensure_ascii=False, indent=2))
    examples_path.write_text(
        json.dumps(
            {
                str(fid): {
                    "label": full_dict[str(fid)],
                    "llm_labeled": fid in llm_labels,
                    "fire_count": counts.get(fid, 0),
                    "examples": examples[fid],
                }
                for fid in ranked[:500]  # save rich snippets for top 500 features
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Saved {len(full_dict):,} feature labels -> {labels_path}")
    print(f"Saved top-500 feature examples -> {examples_path}")
    print("\nSample LLM-generated labels:")
    for fid in to_label[:12]:
        ex0 = examples[fid][0]["text"][:75]
        print(f"  #{fid:>5} ({counts.get(fid,0):>4} fires): {full_dict[str(fid)]}  | e.g. {ex0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
