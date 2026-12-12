"""Server-side run cache: one forward pass per run, views read from it lazily."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import torch

from app.model import LensModel, resid_hook

MAX_TOKENS = 256


@dataclass
class Run:
    run_id: str
    model_key: str
    prompt: str
    chat: bool
    token_ids: list[int]
    n_prompt: int
    resid: torch.Tensor  # [n_layers, T, d_model] on model device
    patterns: torch.Tensor  # [n_layers, n_heads, T, T] on CPU (float16)


class RunStore:
    def __init__(self, capacity: int = 4):
        self.capacity = capacity
        self._runs: OrderedDict[str, Run] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, run: Run) -> None:
        with self._lock:
            self._runs[run.run_id] = run
            self._runs.move_to_end(run.run_id)
            while len(self._runs) > self.capacity:
                self._runs.popitem(last=False)

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                self._runs.move_to_end(run_id)
            return run


@torch.no_grad()
def create_run(model: LensModel, prompt: str, gen_tokens: int = 0, chat: bool = False) -> Run:
    bridge = model.bridge
    toks = model.encode(prompt, chat)  # [1, T] with <bos>
    if toks.shape[1] > MAX_TOKENS:
        raise ValueError(f"prompt is {toks.shape[1]} tokens; max is {MAX_TOKENS}")
    n_prompt = toks.shape[1]
    gen_tokens = max(0, min(gen_tokens, MAX_TOKENS - n_prompt))
    if gen_tokens:
        toks = bridge.generate(toks, max_new_tokens=gen_tokens, do_sample=False, verbose=False)

    n_layers = model.n_layers
    names = {resid_hook(i) for i in range(n_layers)} | {f"blocks.{i}.attn.hook_pattern" for i in range(n_layers)}
    _, cache = bridge.run_with_cache(toks, names_filter=lambda n: n in names)
    resid = torch.stack([cache[resid_hook(i)][0] for i in range(n_layers)])
    patterns = torch.stack([cache[f"blocks.{i}.attn.hook_pattern"][0] for i in range(n_layers)]).to("cpu", torch.float16)
    return Run(
        run_id=uuid.uuid4().hex[:12],
        model_key=model.key,
        prompt=prompt,
        chat=chat,
        token_ids=toks[0].tolist(),
        n_prompt=n_prompt,
        resid=resid,
        patterns=patterns,
    )
