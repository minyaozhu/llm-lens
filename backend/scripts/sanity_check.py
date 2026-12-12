"""Slice-1 sanity check: model + all 26 SAEs load on MPS and behave correctly.

Run from backend/:  uv run python scripts/sanity_check.py [--layers 0,12,25]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil
import torch

from app.model import load_model, load_saes, resid_hook

PROMPT = "The Eiffel Tower is in the city of"


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all", help="comma list of SAE layers or 'all'")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ok = True

    m = load_model("base")
    print(f"model: layers={m.n_layers} heads={m.n_heads} device={m.device} softcap={m.softcap} rss={rss_gb():.1f}GB")

    toks = m.bridge.to_tokens(PROMPT)
    t = time.time()
    with torch.no_grad():
        logits, cache = m.bridge.run_with_cache(toks)
    print(f"forward+cache: {time.time() - t:.2f}s for {toks.shape[1]} tokens")

    # 1. Logit lens on final layer must equal real logits.
    lens = m.lens_logits(cache[resid_hook(m.n_layers - 1)])
    diff = (lens - logits).abs().max().item()
    print(f"[{'PASS' if diff < 1e-3 else 'FAIL'}] final-layer lens == logits (max diff {diff:.2e})")
    ok &= diff < 1e-3

    pred = m.bridge.to_string(logits[0, -1].argmax())
    print(f"[{'PASS' if pred.strip() == 'Paris' else 'FAIL'}] prediction: {pred!r}")
    ok &= pred.strip() == "Paris"

    traj = []
    for layer in range(0, m.n_layers, 3):
        p = m.lens_logits(cache[resid_hook(layer)])[0, -1].softmax(-1)
        traj.append(f"L{layer}:{m.bridge.to_string(p.argmax())!r}")
    print("lens trajectory (last token):", " ".join(traj))

    # 2. Attention patterns.
    pat = cache["blocks.0.attn.hook_pattern"]
    rowsum = pat.sum(-1)
    attn_ok = pat.shape[1] == m.n_heads and torch.allclose(rowsum, torch.ones_like(rowsum), atol=1e-3)
    print(f"[{'PASS' if attn_ok else 'FAIL'}] attention pattern shape {tuple(pat.shape)}, rows sum to 1")
    ok &= attn_ok
    print("layer types:", m.layer_types()[:4], "...")

    # 3. SAEs.
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    saes = load_saes(layers, n_layers=m.n_layers)
    print(f"SAEs loaded: {len(saes)}  rss={rss_gb():.1f}GB")
    for layer, sae in saes.saes.items():
        hook = sae.cfg.metadata.hook_name
        if hook != resid_hook(layer):
            print(f"[FAIL] layer {layer} SAE hook {hook} != {resid_hook(layer)}")
            ok = False
            continue
        x = cache[hook][0, 1:]  # skip <bos>: huge-norm outlier SAEs aren't trained on
        feats = sae.encode(x)
        recon = sae.decode(feats)
        fvu = ((recon - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
        l0 = (feats > 0).float().sum(-1).mean().item()
        if layer in (0, 6, 12, 18, 25) or layers is not None:
            top = feats[-1].topk(3)
            tops = ", ".join(f"#{i}={v:.1f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
            print(f"  L{layer:>2}: d_sae={sae.cfg.d_sae} L0={l0:.0f} var_explained={1 - fvu:.3f} top(last)={tops}")
        if 1 - fvu < 0.5:
            print(f"[FAIL] layer {layer} variance explained {1 - fvu:.3f} < 0.5")
            ok = False
    print(f"[{'PASS' if ok else 'FAIL'}] overall")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
