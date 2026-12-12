"""One-time download of Neuronpedia auto-interp explanations for our Gemma Scope SAEs.

Source: public S3 bucket neuronpedia-datasets (the /api/explanation/export endpoint was retired).
Output: backend/data/cache/labels/{layer}.json  ->  {"<feature index>": "<description>", ...}

Run from backend/:  uv run python scripts/fetch_labels.py [--layers 0,12] [--workers 16]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.labels import LABELS_DIR  # noqa: E402
from app.model import NEURONPEDIA_MODEL, SAE_WIDTH  # noqa: E402

BUCKET = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com"


def list_keys(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = urllib.request.urlopen(url, timeout=30).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return [k for k in keys if k.endswith(".jsonl.gz")]
        token = m.group(1)


def fetch_batch(key: str) -> dict[str, str]:
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(f"{BUCKET}/{key}", timeout=120).read()
            break
        except Exception as e:  # transient S3 / network errors
            if attempt == 3:
                raise
            print(f"  retry {key}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2 ** attempt)
    out: dict[str, str] = {}
    for line in gzip.decompress(raw).decode().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        desc = (rec.get("description") or "").strip()
        idx = str(rec["index"])
        if desc and idx not in out:
            out[idx] = desc
    return out


def fetch_layer(layer: int, pool: ThreadPoolExecutor) -> int:
    sae_id = f"{layer}-gemmascope-res-{SAE_WIDTH}"
    keys = list_keys(f"v1/{NEURONPEDIA_MODEL}/{sae_id}/explanations/")
    labels: dict[str, str] = {}
    for part in pool.map(fetch_batch, keys):
        for k, v in part.items():
            labels.setdefault(k, v)
    path = LABELS_DIR / f"{layer}.json"
    path.write_text(json.dumps(labels, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return len(labels)


def main() -> None:
    import urllib.parse  # noqa: F401  (used in list_keys)

    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    layers = list(range(26)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for layer in layers:
            if (LABELS_DIR / f"{layer}.json").exists() and not args.force:
                print(f"layer {layer}: cached")
                continue
            n = fetch_layer(layer, pool)
            print(f"layer {layer}: {n} labels", flush=True)


if __name__ == "__main__":
    main()
