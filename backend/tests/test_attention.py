"""Attention endpoint tests (loads the real model; SAE preload disabled for speed)."""

import os

os.environ["LLM_LENS_PRELOAD_SAES"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

INDUCTION = "Zorbit quexl plin 4821 marrow. Zorbit quexl plin 4821 marrow. Zorbit quexl"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def run(client):
    return client.post("/api/runs", json={"prompt": INDUCTION}).json()


def test_attention_rows(client, run):
    pos = run["n_prompt"] - 1
    r = client.get(f"/api/runs/{run['run_id']}/attention", params={"layer": 5, "pos": pos})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["layer_type"] in ("sliding_attention", "full_attention")
    assert len(d["heads"]) == run["n_heads"] == 8
    for h in d["heads"]:
        assert len(h["weights"]) == pos + 1  # causal
        assert abs(sum(h["weights"]) - 1) < 2e-2  # fp16 storage + rounding
        assert h["top"][0]["w"] == max(h["top"][i]["w"] for i in range(len(h["top"])))


def test_induction_head_exists(client, run):
    """On a repeated random sequence some head should attend to the token *after* the
    previous occurrence of the current token (classic induction pattern)."""
    toks = [t["text"] for t in run["tokens"]]
    pos = run["n_prompt"] - 1  # last ' quexl' (third occurrence)
    prev = [i for i in range(1, pos) if toks[i] == toks[pos]]
    assert prev, toks
    targets = {i + 1 for i in prev}
    best = 0.0
    for layer in range(run["n_layers"]):
        d = client.get(f"/api/runs/{run['run_id']}/attention", params={"layer": layer, "pos": pos}).json()
        for h in d["heads"]:
            best = max(best, sum(h["weights"][t] for t in targets))
    assert best > 0.3, f"max induction attention {best:.2f}"


def test_head_matrix(client, run):
    T = len(run["tokens"])
    r = client.get(f"/api/runs/{run['run_id']}/attention/head", params={"layer": 3, "head": 2})
    assert r.status_code == 200, r.text
    rows = r.json()["rows"]
    assert len(rows) == T and [len(x) for x in rows] == list(range(1, T + 1))
    assert rows[0] == [1.0]


def test_attention_errors(client, run):
    rid = run["run_id"]
    assert client.get(f"/api/runs/{rid}/attention", params={"layer": 0, "pos": 999}).status_code == 400
    assert client.get(f"/api/runs/{rid}/attention/head", params={"layer": 0, "head": 8}).status_code == 400
