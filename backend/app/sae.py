"""SAE feature analysis over cached runs."""

from __future__ import annotations

import logging
import threading

import torch

from app.labels import label, neuronpedia_url
from app.model import SaeSet, load_saes

log = logging.getLogger(__name__)


class SaeManager:
    """Loads all 26 SAEs once in a background thread; callers wait until ready."""

    def __init__(self, device_lock: threading.Lock | None = None) -> None:
        self.device_lock = device_lock
        self.saes: SaeSet | None = None
        self.error: str | None = None
        self._ready = threading.Event()
        self._started = False
        self._lock = threading.Lock()

    def start(self, n_layers: int = 26) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True

        def work() -> None:
            try:
                self.saes = load_saes(n_layers=n_layers, device_lock=self.device_lock)
            except Exception as e:  # surfaced via /api/sae/status
                log.exception("SAE loading failed")
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self._ready.set()

        threading.Thread(target=work, name="sae-loader", daemon=True).start()

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.saes is not None

    def wait(self, timeout: float = 300) -> SaeSet:
        self.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("SAEs are still loading")
        if self.saes is None:
            raise RuntimeError(self.error or "SAE loading failed")
        return self.saes


@torch.no_grad()
def features_at(saes: SaeSet, resid: torch.Tensor, layer: int, pos: int, k: int = 20) -> dict:
    """Top-k active features for one (layer, position) plus reconstruction stats."""
    sae = saes[layer]
    x_all = resid[layer]  # [T, d]
    feats_all = sae.encode(x_all)  # [T, d_sae]
    recon_all = sae.decode(feats_all)

    x, f, r = x_all[pos], feats_all[pos], recon_all[pos]
    n_active = int((f > 0).sum())
    top = f.topk(min(k, max(n_active, 1)))
    features = [
        {"id": int(i), "act": float(v), "label": label(layer, int(i)), "url": neuronpedia_url(layer, int(i))}
        for v, i in zip(top.values.tolist(), top.indices.tolist())
        if v > 0
    ]

    # Token-level fidelity.
    err = (x - r).pow(2).sum()
    cos = torch.nn.functional.cosine_similarity(x, r, dim=0)
    # Layer-level variance explained over the run, excluding <bos> (huge-norm outlier).
    xs, rs = x_all[1:], recon_all[1:]
    var_expl = None
    if xs.shape[0] > 1:
        var_expl = float(1 - (xs - rs).pow(2).sum() / (xs - xs.mean(0)).pow(2).sum())
    return {
        "layer": layer,
        "pos": pos,
        "is_bos": pos == 0,
        "features": features,
        "stats": {
            "l0": n_active,
            "d_sae": int(sae.cfg.d_sae),
            "cosine": float(cos),
            "rel_error": float(err / x.pow(2).sum().clamp_min(1e-8)),
            "run_var_explained": var_expl,
        },
    }


@torch.no_grad()
def feature_acts(saes: SaeSet, resid: torch.Tensor, layer: int, feature: int) -> dict:
    """Activation of one feature at every position of the run."""
    sae = saes[layer]
    acts = sae.encode(resid[layer])[:, feature]
    return {
        "layer": layer,
        "feature": feature,
        "label": label(layer, feature),
        "url": neuronpedia_url(layer, feature),
        "acts": acts.cpu().tolist(),
        "max": float(acts.max()),
    }
