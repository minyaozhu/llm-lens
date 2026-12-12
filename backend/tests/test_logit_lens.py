"""End-to-end tests for runs + logit lens (loads the real model; ~10s)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_run_and_lens(client):
    r = client.post("/api/runs", json={"prompt": "The Eiffel Tower is in the city of"})
    assert r.status_code == 200, r.text
    d = r.json()
    T = len(d["tokens"])
    assert d["tokens"][0]["text"] == "<bos>"
    assert d["n_prompt"] == T == 9
    assert len(d["lens"]["ids"]) == d["n_layers"] == 26
    assert len(d["lens"]["ids"][0]) == T and len(d["lens"]["ids"][0][0]) == 5
    last_top = d["lens"]["ids"][-1][-1][0]
    assert d["vocab"][str(last_top)] == " Paris"
    probs = d["lens"]["probs"][-1][-1]
    assert probs == sorted(probs, reverse=True) and 0 < probs[0] <= 1


def test_generation_and_track(client):
    r = client.post("/api/runs", json={"prompt": "The capital of France is", "gen_tokens": 4})
    d = r.json()
    assert len(d["tokens"]) == d["n_prompt"] + 4
    t = client.get(f"/api/runs/{d['run_id']}/track", params={"token": " Paris"})
    assert t.status_code == 200, t.text
    tr = t.json()
    assert tr["token_text"] == " Paris" and not tr["multi_token"]
    assert len(tr["ranks"]) == 26
    pos = d["n_prompt"] - 1
    assert tr["ranks"][-1][pos] < 50  # Paris is a strong candidate after "...France is"
    # consistency: tracking the grid's own top-1 token gives rank 0 and the same prob
    top_id = d["lens"]["ids"][12][pos][0]
    t2 = client.get(f"/api/runs/{d['run_id']}/track", params={"token": d["vocab"][str(top_id)]}).json()
    assert t2["token_id"] == top_id
    assert t2["ranks"][12][pos] == 0
    assert abs(t2["probs"][12][pos] - d["lens"]["probs"][12][pos][0]) < 1e-4


def test_errors(client):
    assert client.get("/api/runs/nope/track", params={"token": "x"}).status_code == 404
    assert client.post("/api/runs", json={"prompt": "hi " * 400}).status_code == 400
