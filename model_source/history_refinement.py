"""Apply the validated history-based swaps to the v22 submission."""

import json
from pathlib import Path

import numpy as np

from catalog_history import OUT as CATALOG_HISTORY
from catalog_timeline import refine
from check_submission import check
from main import submit
from memory_expansion import swap
from metadata_allocation import DATA, OUT as V22, SUBMISSION as V22_CSV, V04
from review_pair_history import OUT as PAIR_HISTORY
from v04_rival_fusion import read_anchors


OUT = Path("outputs/v23_review_history")
SUBMISSION = Path("submission/v23_review_history/2024320335_final.csv")
CATALOG_WEIGHT, CATALOG_MARGIN = .3, .15
REVIEW_MARGIN = .008


def main():
    with np.load(PAIR_HISTORY / "test_scores.npz") as saved:
        items, qids, pool, ends, known, paired = (
            saved[key] for key in ("items", "qids", "pool", "ends", "known", "paired"))
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(V22 / "test_catalog_timeline.npz") as old, np.load(CATALOG_HISTORY / "test_scores.npz") as new:
        for cache in (old, new):
            if not np.array_equal(items, cache["items"]) or not np.array_equal(qids, cache["qids"]):
                raise ValueError("Timeline and review candidates are out of order")
        anchors = read_anchors(V22_CSV, qids, ids)
        catalog = refine(items, known, anchors, new["scores"], old["scores"], CATALOG_WEIGHT, CATALOG_MARGIN)
    result = swap(pool, ends, catalog, known, paired, REVIEW_MARGIN, compare_all=True)

    indexed = known[anchors]
    if not (np.array_equal(known[result], indexed) and np.array_equal(catalog[indexed], anchors[indexed])
            and np.array_equal(result[~indexed], catalog[~indexed])):
        raise ValueError("History reranking altered an unexpected slot")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    report = {"queries": len(result), "changed": int((result != anchors).any(1).sum()),
              "catalog_changes": int((catalog != anchors).any(1).sum()),
              "review_pair_changes": int((result != catalog).any(1).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prediction_changes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
