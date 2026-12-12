"""FastAPI app for the LLM Internal-State Explorer."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.attention import attention_from, head_matrix
from app.logit_lens import lens_grid, track_token
from app.model import MODELS, LensModel, load_model
from app.runs import MAX_TOKENS, RunStore, create_run
from app.sae import SaeManager, feature_acts, features_at
from app.steering import SteerSpec, steer_compare

log = logging.getLogger("llm_lens")


class State:
    models: dict[str, LensModel] = {}
    runs = RunStore()
    gpu = threading.Lock()  # serialize all model work (MPS is not thread-safe)
    saes = SaeManager(device_lock=gpu)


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
    if os.environ.get("LLM_LENS_PRELOAD_SAES", "1") == "1":
        State.saes.start()
    yield


app = FastAPI(title="LLM Internal-State Explorer", lifespan=lifespan)


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    gen_tokens: int = Field(0, ge=0, le=128)
    model: str = "base"
    chat: bool = True  # only applies to the -it model: wrap prompt in the chat template


def use_chat(req_model: str, chat: bool) -> bool:
    return req_model == "it" and chat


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
    return {
        "ok": True,
        "loaded_models": list(State.models),
        "max_tokens": MAX_TOKENS,
        "saes_ready": State.saes.ready,
        "saes_error": State.saes.error,
    }


@app.post("/api/runs")
def post_run(req: RunRequest):
    model = get_model(req.model)
    with State.gpu:
        try:
            run = create_run(model, req.prompt, req.gen_tokens, use_chat(req.model, req.chat))
        except ValueError as e:
            raise HTTPException(400, str(e))
        grid = lens_grid(model, run.resid)
    State.runs.put(run)
    tok = model.tokenizer
    vocab = sorted({i for layer in grid["ids"] for pos in layer for i in pos})
    return {
        "run_id": run.run_id,
        "model": run.model_key,
        "chat": run.chat,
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


def get_saes():
    try:
        return State.saes.wait()
    except TimeoutError as e:
        raise HTTPException(503, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))


def check_cell(run, layer: int, pos: int | None = None) -> None:
    if not 0 <= layer < run.resid.shape[0]:
        raise HTTPException(400, f"layer must be in [0, {run.resid.shape[0] - 1}]")
    if pos is not None and not 0 <= pos < len(run.token_ids):
        raise HTTPException(400, f"pos must be in [0, {len(run.token_ids) - 1}]")


@app.get("/api/runs/{run_id}/sae")
def get_sae(run_id: str, layer: int, pos: int, k: int = 20):
    run = get_run(run_id)
    check_cell(run, layer, pos)
    saes = get_saes()
    with State.gpu:
        return features_at(saes, run.resid, layer, pos, k=max(1, min(k, 100)))


@app.get("/api/runs/{run_id}/sae/feature")
def get_sae_feature(run_id: str, layer: int, id: int):
    run = get_run(run_id)
    check_cell(run, layer)
    saes = get_saes()
    if not 0 <= id < saes[layer].cfg.d_sae:
        raise HTTPException(400, "feature id out of range")
    with State.gpu:
        return feature_acts(saes, run.resid, layer, id)


@app.get("/api/runs/{run_id}/attention")
def get_attention(run_id: str, layer: int, pos: int):
    run = get_run(run_id)
    check_cell(run, layer, pos)
    model = get_model(run.model_key)
    return {"layer_type": model.layer_types()[layer], **attention_from(run.patterns, layer, pos)}


@app.get("/api/runs/{run_id}/attention/head")
def get_attention_head(run_id: str, layer: int, head: int):
    run = get_run(run_id)
    check_cell(run, layer)
    if not 0 <= head < run.patterns.shape[1]:
        raise HTTPException(400, f"head must be in [0, {run.patterns.shape[1] - 1}]")
    return head_matrix(run.patterns, layer, head)


class SteerFeatureReq(BaseModel):
    layer: int = Field(ge=0, le=25)
    id: int = Field(ge=0)
    strength: float = Field(ge=-10, le=10)  # multiple of the layer's mean residual norm


class SteerRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: str = "base"
    chat: bool = True
    gen_tokens: int = Field(32, ge=1, le=128)
    features: list[SteerFeatureReq] = Field(default_factory=list, max_length=16)


@app.post("/api/steer")
def post_steer(req: SteerRequest):
    model = get_model(req.model)
    saes = get_saes()
    for f in req.features:
        if f.id >= saes[f.layer].cfg.d_sae:
            raise HTTPException(400, f"feature id {f.id} out of range")
    specs = [SteerSpec(f.layer, f.id, f.strength) for f in req.features]
    with State.gpu:
        toks = model.encode(req.prompt, use_chat(req.model, req.chat))
        if toks.shape[1] + req.gen_tokens > MAX_TOKENS:
            raise HTTPException(400, f"prompt + generation exceeds {MAX_TOKENS} tokens")
        res = steer_compare(model, saes, toks, specs, req.gen_tokens)
    return {"model": req.model, "chat": use_chat(req.model, req.chat), **res}


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: str):
    """JSON dump of a run: tokens + full logit-lens grid (attention/SAE data are fetched on demand)."""
    run = get_run(run_id)
    model = get_model(run.model_key)
    with State.gpu:
        grid = lens_grid(model, run.resid)
    tok = model.tokenizer
    return {
        "run_id": run.run_id,
        "model": run.model_key,
        "model_name": MODELS[run.model_key],
        "chat": run.chat,
        "prompt": run.prompt,
        "n_prompt": run.n_prompt,
        "tokens": tokens_payload(model, run.token_ids),
        "layer_types": model.layer_types(),
        "logit_lens": {
            "top_tokens": [[[tok.decode([i]) for i in cell] for cell in layer] for layer in grid["ids"]],
            **grid,
        },
    }
