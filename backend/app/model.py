"""Model + SAE loading for the LLM Internal-State Explorer.

Uses TransformerLens v4 `TransformerBridge` (HookedTransformer was removed in v4)
with *no weight processing*, so residual-stream activations match the raw HF model
that Gemma Scope SAEs were trained on.
"""

from __future__ import annotations

import os

# Xet downloads fail on this network; force plain HTTP before HF libs are imported.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field

import torch
from sae_lens import SAE
from transformer_lens.model_bridge import TransformerBridge

log = logging.getLogger(__name__)

MODELS = {
    "base": "google/gemma-2-2b",
    "it": "google/gemma-2-2b-it",
}
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_WIDTH = "16k"
NEURONPEDIA_MODEL = "gemma-2-2b"


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resid_hook(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_post"


@dataclass
class LensModel:
    """A loaded model plus helpers for reading its internal state."""

    key: str
    bridge: TransformerBridge
    device: str

    @property
    def n_layers(self) -> int:
        return self.bridge.cfg.n_layers

    @property
    def n_heads(self) -> int:
        return self.bridge.cfg.n_heads

    @property
    def tokenizer(self):
        return self.bridge.tokenizer

    @property
    def softcap(self) -> float | None:
        return self.bridge.original_model.config.final_logit_softcapping

    def layer_types(self) -> list[str]:
        """'sliding_attention' / 'full_attention' per layer (Gemma-2 alternates)."""
        types = getattr(self.bridge.original_model.config, "layer_types", None)
        if types:
            return list(types)
        return ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(self.n_layers)]

    def encode(self, prompt: str, chat: bool = False) -> torch.Tensor:
        """Tokenize to [1, T] with <bos>. chat=True wraps the prompt in the model's chat template
        (a user turn + start of the model turn), which is what the -it model expects."""
        if chat:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            return self.bridge.to_tokens(text, prepend_bos=False)  # template already starts with <bos>
        return self.bridge.to_tokens(prompt)

    @torch.no_grad()
    def lens_logits(self, resid: torch.Tensor) -> torch.Tensor:
        """Residual stream -> logits via final RMSNorm, unembed and logit soft-cap.

        Applied to the last layer's resid_post this reproduces the model's real logits exactly.
        """
        hf = self.bridge.original_model
        logits = hf.lm_head(hf.model.norm(resid))
        cap = self.softcap
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return logits


@dataclass
class SaeSet:
    """Gemma Scope residual-stream SAEs, one per layer."""

    saes: dict[int, SAE] = field(default_factory=dict)

    def __getitem__(self, layer: int) -> SAE:
        return self.saes[layer]

    def __len__(self) -> int:
        return len(self.saes)

    @staticmethod
    def neuronpedia_id(layer: int) -> str:
        return f"{NEURONPEDIA_MODEL}/{layer}-gemmascope-res-{SAE_WIDTH}"


def load_model(key: str = "base", device: str | None = None, dtype: str | None = None) -> LensModel:
    device = device or default_device()
    dtype_name = dtype or os.environ.get("LLM_LENS_DTYPE", "float32")
    t = time.time()
    bridge = TransformerBridge.boot_transformers(MODELS[key], device=device, dtype=DTYPES[dtype_name])
    bridge.enable_compatibility_mode(no_processing=True, disable_warnings=True)
    bridge.eval()
    log.info("loaded %s on %s (%s) in %.1fs", MODELS[key], device, dtype_name, time.time() - t)
    return LensModel(key=key, bridge=bridge, device=device)


def load_saes(
    layers: list[int] | None = None,
    device: str | None = None,
    n_layers: int = 26,
    device_lock: "threading.Lock | None" = None,
) -> SaeSet:
    """Load Gemma Scope SAEs.

    Each SAE is read on CPU, then moved to `device` while holding `device_lock` (if given):
    MPS aborts the process if two threads use it at once, so this must not overlap a forward pass.
    """
    device = device or default_device()
    layers = list(range(n_layers)) if layers is None else layers
    out = SaeSet()
    t = time.time()
    for layer in layers:
        sae = SAE.from_pretrained(SAE_RELEASE, f"layer_{layer}/width_{SAE_WIDTH}/canonical", device="cpu")
        sae.eval()
        if device != "cpu":
            with device_lock or contextlib.nullcontext():
                sae.to(device)
        out.saes[layer] = sae
    log.info("loaded %d SAEs in %.1fs", len(out), time.time() - t)
    return out
