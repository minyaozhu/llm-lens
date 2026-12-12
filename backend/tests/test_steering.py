"""Steering, -it chat model and export tests (loads base + it models and all SAEs)."""

import pytest
from fastapi.testclient import TestClient

from app.labels import layer_labels
from app.main import State, app

PROMPT = "My favorite thing to do on the weekend is"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        State.saes.wait()
        yield c


def food_feature() -> int:
    for k, v in layer_labels(6).items():
        if "dietary habits and food" in v:
            return int(k)
    pytest.skip("food feature label not found")


def test_steer_zero_strength_matches_baseline(client):
    r = client.post("/api/steer", json={"prompt": PROMPT, "gen_tokens": 12, "features": [{"layer": 6, "id": 1, "strength": 0}]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["baseline"] == d["steered"] and d["baseline"]


def test_steer_changes_output_toward_concept(client):
    fid = food_feature()
    r = client.post("/api/steer", json={"prompt": PROMPT, "gen_tokens": 16, "features": [{"layer": 6, "id": fid, "strength": 0.5}]})
    d = r.json()
    assert d["steered"] != d["baseline"]
    assert any(w in d["steered"].lower() for w in ("eat", "food", "cook", "breakfast", "meal"))
    assert d["applied"][0]["abs_strength"] == pytest.approx(0.5 * d["layer_norms"]["6"], rel=1e-2)


def test_steer_validation(client):
    assert client.post("/api/steer", json={"prompt": PROMPT, "features": [{"layer": 6, "id": 99999, "strength": 1}]}).status_code == 400
    assert client.post("/api/steer", json={"prompt": PROMPT, "features": [{"layer": 30, "id": 1, "strength": 1}]}).status_code == 422


def test_it_model_chat_template_and_export(client):
    r = client.post("/api/runs", json={"prompt": "What is the capital of France?", "model": "it", "gen_tokens": 12})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["model"] == "it" and d["chat"] is True
    texts = [t["text"] for t in d["tokens"]]
    assert texts[0] == "<bos>" and texts.count("<bos>") == 1
    assert "<start_of_turn>" in texts
    gen = "".join(texts[d["n_prompt"] :])
    assert "Paris" in gen, gen
    e = client.get(f"/api/runs/{d['run_id']}/export").json()
    assert e["model_name"] == "google/gemma-2-2b-it" and e["prompt"] == "What is the capital of France?"
    assert len(e["logit_lens"]["top_tokens"]) == 26 and len(e["logit_lens"]["top_tokens"][0]) == len(texts)
