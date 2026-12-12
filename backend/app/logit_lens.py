"""Logit lens computations over a cached run."""

from __future__ import annotations

import torch

from app.model import LensModel, resid_hook


def decode_token(tokenizer, token_id: int) -> str:
    return tokenizer.decode([token_id])


@torch.no_grad()
def lens_grid(model: LensModel, resid: torch.Tensor, k: int = 5) -> dict:
    """Top-k predictions for every (layer, position).

    resid: [n_layers, T, d_model] residual stream after each block.
    Returns {"ids": [L][T][k], "probs": [L][T][k], "entropy": [L][T]}.
    """
    ids, probs, ent = [], [], []
    for layer in range(resid.shape[0]):
        logp = model.lens_logits(resid[layer]).float().log_softmax(-1)  # [T, V]
        top = logp.topk(k, dim=-1)
        ids.append(top.indices.cpu().tolist())
        probs.append(top.values.exp().cpu().tolist())
        ent.append((-(logp.exp() * logp).sum(-1)).cpu().tolist())
    return {"ids": ids, "probs": probs, "entropy": ent}


@torch.no_grad()
def track_token(model: LensModel, resid: torch.Tensor, token_id: int) -> dict:
    """Probability and rank (0 = top) of one token at every (layer, position)."""
    probs, ranks = [], []
    for layer in range(resid.shape[0]):
        logits = model.lens_logits(resid[layer]).float()  # [T, V]
        tgt = logits[:, token_id : token_id + 1]
        ranks.append((logits > tgt).sum(-1).cpu().tolist())
        probs.append(logits.softmax(-1)[:, token_id].cpu().tolist())
    return {"probs": probs, "ranks": ranks}


__all__ = ["lens_grid", "track_token", "decode_token", "resid_hook"]
