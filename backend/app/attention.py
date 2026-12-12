"""Attention-pattern views over a cached run (patterns live on CPU; no GPU lock needed)."""

from __future__ import annotations

import torch


def _round(xs: list[float], nd: int = 5) -> list[float]:
    return [round(x, nd) for x in xs]


def attention_from(patterns: torch.Tensor, layer: int, pos: int) -> dict:
    """Where token `pos` attends in each head of `layer` (causal: sources 0..pos).

    patterns: [n_layers, n_heads, T, T] (query, key).
    """
    rows = patterns[layer, :, pos, : pos + 1].float()  # [H, pos+1]
    heads = []
    for h in range(rows.shape[0]):
        w = rows[h]
        p = w.clamp_min(1e-12)
        top = w.topk(min(3, w.shape[0]))
        heads.append(
            {
                "head": h,
                "weights": _round(w.tolist()),
                "bos": float(w[0]),
                "self": float(w[pos]),
                "prev": float(w[pos - 1]) if pos > 0 else 0.0,
                "entropy": float(-(p * p.log()).sum()),
                "top": [{"pos": int(i), "w": float(v)} for v, i in zip(top.values.tolist(), top.indices.tolist())],
            }
        )
    return {"layer": layer, "pos": pos, "heads": heads}


def head_matrix(patterns: torch.Tensor, layer: int, head: int) -> dict:
    """Full [T, T] (query x key) pattern for one head, lower-triangular rows."""
    m = patterns[layer, head].float()
    T = m.shape[0]
    rows = [_round(m[q, : q + 1].tolist(), 4) for q in range(T)]
    return {"layer": layer, "head": head, "rows": rows}
