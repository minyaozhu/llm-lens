"""FastAPI app for the LLM Internal-State Explorer."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.logit_lens import lens_grid, track_token
from app.model import MODELS, LensModel, load_model
from app.runs import MAX_TOKENS, RunStore, create_run

log = logging.getLogger("llm_lens")


class State:
    models: dict[str, LensModel] = {}
    runs = RunStore()
    gpu = threading.Lock()  # serialize all model work


def get_model(key: str) -> LensModel:
    if key not in MODELS:
        raise HTTPException(400, f"unknown model {key!r}; options: {list(MODELS)}")
    if key not in State.models:
        with State.gpu:
            if key not in State.models:
                State.models[key] = load_model(key)
    return State.models[key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    if os.environ.get("LLM_LENS_PRELOAD", "1") == "1":
        get_model("base")
    yield


app = FastAPI(title="LLM Internal-State Explorer", lifespan=lifespan)


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    gen_tokens: int = Field(0, ge=0, le=128)
    model: str = "base"


def tokens_payload(model: LensModel, ids: list[int]) -> list[dict]:
    tok = model.tokenizer
    return [{"id": i, "text": tok.decode([i])} for i in ids]


def get_run(run_id: str):
    run = State.runs.get(run_id)
    if run is None:
        raise HTTPException(404, "run not found (expired from cache?) — re-run the prompt")
    return run


@app.get("/api/health")
def health():
    return {"ok": True, "loaded_models": list(State.models), "max_tokens": MAX_TOKENS}


@app.post("/api/runs")
def post_run(req: RunRequest):
    model = get_model(req.model)
    with State.gpu:
        try:
            run = create_run(model, req.prompt, req.gen_tokens)
        except ValueError as e:
            raise HTTPException(400, str(e))
        grid = lens_grid(model, run.resid)
    State.runs.put(run)
    tok = model.tokenizer
    vocab = sorted({i for layer in grid["ids"] for pos in layer for i in pos})
    return {
        "run_id": run.run_id,
        "model": run.model_key,
        "n_layers": model.n_layers,
        "n_heads": model.n_heads,
        "layer_types": model.layer_types(),
        "n_prompt": run.n_prompt,
        "tokens": tokens_payload(model, run.token_ids),
        "lens": grid,
        "vocab": {str(i): tok.decode([i]) for i in vocab},
    }


@app.get("/api/runs/{run_id}/track")
def get_track(run_id: str, token: str):
    run = get_run(run_id)
    model = get_model(run.model_key)
    ids = model.tokenizer.encode(token, add_special_tokens=False)
    if not ids:
        raise HTTPException(400, "token string is empty after tokenization")
    with State.gpu:
        res = track_token(model, run.resid, ids[0])
    return {
        "token_id": ids[0],
        "token_text": model.tokenizer.decode([ids[0]]),
        "multi_token": len(ids) > 1,
        **res,
    }
