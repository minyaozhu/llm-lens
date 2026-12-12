"""Local cache of Neuronpedia feature explanations (see scripts/fetch_labels.py)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.model import NEURONPEDIA_MODEL, SAE_WIDTH

LABELS_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "labels"


@lru_cache(maxsize=32)
def layer_labels(layer: int) -> dict[str, str]:
    path = LABELS_DIR / f"{layer}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def label(layer: int, feature: int) -> str | None:
    return layer_labels(layer).get(str(feature))


def neuronpedia_url(layer: int, feature: int) -> str:
    return f"https://www.neuronpedia.org/{NEURONPEDIA_MODEL}/{layer}-gemmascope-res-{SAE_WIDTH}/{feature}"
