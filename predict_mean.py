"""Exact, local replay of the archived DATA304 official mean decision."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

EXPECTED_FILE = "2024320335_final.csv"
EXPECTED_SHA256 = "b14ba994505f12e7b8a55530f53a43a5f668803057ea9f3fce0d4c7e0cb055f1"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def final_selection(old, pool, price, live, seats, adjustment):
    """Select the best eligible cold items, preserving every other position."""
    if not (pool.shape == price.shape == live.shape == adjustment.shape):
        raise ValueError("Menu arrays must have identical shapes")
    if old.ndim != 2 or old.shape[1] != 10 or old.shape[0] != pool.shape[0]:
        raise ValueError("Malformed incumbent lists")
    if seats.shape != (len(old),) or live.dtype != np.bool_:
        raise ValueError("Malformed eligibility mask or seat counts")
    row, col, incumbent_slot = np.where((old[:, :, None] == pool[:, None, :]) & live[:, None, :])
    if not (np.array_equal(np.bincount(row, minlength=len(old)), seats)
            and np.all(incumbent_slot < seats[row])):
        raise ValueError("Menu is out of alignment with its incumbent list")
    scores = np.where(live, price + adjustment, -np.inf)
    if not np.isfinite(scores[live]).all():
        raise ValueError("An eligible menu score is non-finite")
    order = np.argsort(-scores, axis=1, kind="stable")
    chosen = old.copy()
    chosen[row, col] = pool[row, order[row, incumbent_slot]]
    if np.any(np.diff(np.sort(chosen, axis=1), axis=1) <= 0):
        raise ValueError("A prediction contains duplicate products")
    return chosen


def infer(data, asset, out):
    catalog_file, query_file = (data / s for s in ("catalog.json", "test_queries.json"))
    with np.load(asset, allow_pickle=False) as archive:
        for file in (catalog_file, query_file):
            if sha256(file) != archive[file.stem + "_sha256"].item():
                raise ValueError(f"Official input fingerprint mismatch: {file.name}")
        catalog = json.loads(catalog_file.read_bytes())
        queries = json.loads(query_file.read_bytes())
        catalog_ids = [item["item_id"] for item in catalog]
        query_ids = [query["query_id"] for query in queries]
        if len(catalog_ids) != 50000 or len(set(catalog_ids)) != 50000:
            raise ValueError("Expected 50,000 unique official catalog products")
        if len(query_ids) != 19858 or len(set(query_ids)) != 19858:
            raise ValueError("Expected 19,858 unique official queries")
        chosen = final_selection(*(archive[k] for k in ("old", "pool", "price", "live", "seats", "adjustment")))
    if len(chosen) != len(query_ids) or np.any(chosen < 0) or np.any(chosen >= len(catalog_ids)):
        raise ValueError("Prediction dimensions or product indices are invalid")
    out.mkdir(parents=True, exist_ok=True)
    target = out / EXPECTED_FILE
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=out, delete=False) as f:
        tmp = Path(f.name)
        writer = csv.writer(f)
        writer.writerow(["query_id", *[f"item_id_{i}" for i in range(1, 11)]])
        writer.writerows((query, *[catalog_ids[i] for i in indices]) for query, indices in zip(query_ids, chosen, strict=True))
    try:
        if sha256(tmp) != EXPECTED_SHA256:
            raise ValueError("Replay CSV does not match the recorded best file")
        if target.exists() and sha256(target) != EXPECTED_SHA256:
            raise FileExistsError("Refusing to replace a different existing submission CSV")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{target} ({len(query_ids)} x 10, SHA-256 {EXPECTED_SHA256})")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--archive", type=Path,
        default=Path(__file__).resolve().parent / "assets" / "official_mean.npz",
        help="Override the bundled official mean score archive",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/final"))
    options = parser.parse_args()
    infer(options.data, options.archive, options.out)


if __name__ == "__main__":
    main()
