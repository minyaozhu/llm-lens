"""Feature steering: add `strength * W_dec[feature]` to the residual stream during generation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from app.model import LensModel, SaeSet, resid_hook


@dataclass
class SteerSpec:
    layer: int
    feature: int
    strength: float


def build_hooks(saes: SaeSet, specs: list[SteerSpec]) -> list[tuple[str, object]]:
    """One forward hook per layer that adds the summed (unit-norm) decoder directions.

    Gemma Scope decoder rows are unit-norm, so `strength` is in residual-stream units.
    Position 0 (<bos>) is left untouched: its residual norm is huge and steering it does nothing useful.
    """
    per_layer: dict[int, torch.Tensor] = defaultdict(lambda: 0)  # type: ignore[assignment]
    for s in specs:
        if s.strength == 0:
            continue
        w = saes[s.layer].W_dec[s.feature]
        per_layer[s.layer] = per_layer[s.layer] + s.strength * (w / w.norm())

    hooks = []
    for layer, vec in per_layer.items():

        def hook(resid, hook=None, _vec=vec):  # resid: [batch, pos, d_model]
            if resid.shape[1] > 1:
                resid[:, 1:] = resid[:, 1:] + _vec.to(resid.dtype)
            else:  # KV-cached generation step: single new token
                resid = resid + _vec.to(resid.dtype)
            return resid

        hooks.append((resid_hook(layer), hook))
    return hooks


@torch.no_grad()
def generate(model: LensModel, toks: torch.Tensor, max_new_tokens: int, hooks=None) -> list[int]:
    """Greedy continuation; returns only the new token ids."""
    bridge = model.bridge
    if hooks:
        with bridge.hooks(fwd_hooks=hooks):
            out = bridge.generate(toks, max_new_tokens=max_new_tokens, do_sample=False, verbose=False)
    else:
        out = bridge.generate(toks, max_new_tokens=max_new_tokens, do_sample=False, verbose=False)
    return out[0, toks.shape[1] :].tolist()


@torch.no_grad()
def layer_norms(model: LensModel, toks: torch.Tensor, layers: set[int]) -> dict[int, float]:
    """Mean residual-stream norm (excluding <bos>) at each layer, for relative steering strengths."""
    names = {resid_hook(L) for L in layers}
    _, cache = model.bridge.run_with_cache(toks, names_filter=lambda n: n in names)
    out = {}
    for L in layers:
        r = cache[resid_hook(L)][0]
        r = r[1:] if r.shape[0] > 1 else r
        out[L] = float(r.norm(dim=-1).mean())
    return out


def steer_compare(model: LensModel, saes: SaeSet, toks: torch.Tensor, specs: list[SteerSpec], max_new_tokens: int, relative: bool = True) -> dict:
    """Baseline vs steered greedy generations.

    relative=True: each spec.strength is a multiple of that layer's mean residual norm on this prompt
    (norms grow ~100 -> ~600 from early to late layers, so raw strengths don't transfer across layers).
    """
    norms = layer_norms(model, toks, {s.layer for s in specs}) if specs else {}
    abs_specs = [SteerSpec(s.layer, s.feature, s.strength * norms[s.layer] if relative else s.strength) for s in specs]
    base_ids = generate(model, toks, max_new_tokens)
    steer_ids = generate(model, toks, max_new_tokens, build_hooks(saes, abs_specs))
    dec = model.tokenizer.decode
    return {
        "baseline": dec(base_ids, skip_special_tokens=True),
        "steered": dec(steer_ids, skip_special_tokens=True),
        "baseline_ids": base_ids,
        "steered_ids": steer_ids,
        "applied": [{"layer": s.layer, "id": s.feature, "abs_strength": round(s.strength, 2)} for s in abs_specs],
        "layer_norms": {str(k): round(v, 1) for k, v in norms.items()},
    }
