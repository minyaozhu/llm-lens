"""SAE endpoint tests (loads model + all 26 SAEs; ~40s from cache)."""

import pytest
from fastapi.testclient import TestClient

from app.main import State, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        State.saes.wait()
        yield c


@pytest.fixture(scope="module")
def run(client):
    return client.post("/api/runs", json={"prompt": "The Eiffel Tower is in the city of"}).json()


def test_sae_top_features(client, run):
    pos = run["n_prompt"] - 1
    r = client.get(f"/api/runs/{run['run_id']}/sae", params={"layer": 12, "pos": pos})
    assert r.status_code == 200, r.text
    d = r.json()
    feats = d["features"]
    assert 1 <= len(feats) <= 20
    acts = [f["act"] for f in feats]
    assert acts == sorted(acts, reverse=True) and acts[0] > 0
    assert feats[0]["url"].startswith("https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-res-16k/")
    assert any(f["label"] for f in feats), "expected Neuronpedia labels (run scripts/fetch_labels.py)"
    s = d["stats"]
    assert s["d_sae"] == 16384 and s["l0"] > 0
    assert 0.5 < s["cosine"] <= 1.0
    assert s["run_var_explained"] is not None and s["run_var_explained"] > 0.5


def test_feature_acts_consistent(client, run):
    pos = run["n_prompt"] - 1
    top = client.get(f"/api/runs/{run['run_id']}/sae", params={"layer": 12, "pos": pos}).json()["features"][0]
    r = client.get(f"/api/runs/{run['run_id']}/sae/feature", params={"layer": 12, "id": top["id"]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["acts"]) == len(run["tokens"])
    assert abs(d["acts"][pos] - top["act"]) < 1e-3
    assert d["max"] >= top["act"] - 1e-3


def test_sae_errors(client, run):
    rid = run["run_id"]
    assert client.get(f"/api/runs/{rid}/sae", params={"layer": 26, "pos": 0}).status_code == 400
    assert client.get(f"/api/runs/{rid}/sae", params={"layer": 0, "pos": 999}).status_code == 400
    assert client.get(f"/api/runs/{rid}/sae/feature", params={"layer": 0, "id": 99999}).status_code == 400
