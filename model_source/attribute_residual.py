"""Test one attribute-supported exchange without refitting the cached ranker."""

import csv
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from lexical_residual import OUT
from retrieval_audit import ERRORS, baseline, changes, describe, ranks_of, update_experiments


def recover(items, pool, features, reranker, anchor, known, prior, *, eligible=None):
    result = anchor.copy()
    for q, (candidates, selected) in enumerate(zip(pool, anchor)):
        current = candidates[:, None] == selected[None, :]
        unindexed = ~known[candidates]
        if eligible is not None:
            unindexed &= eligible[q]
        add = np.flatnonzero(unindexed & ~current.any(1))
        drop = np.flatnonzero(unindexed & current.any(1))
        if not len(add) or not len(drop):
            continue
        attrs = features[q, :, -17:]
        numeric = (attrs[add, 12, None] > 0) & (attrs[add, 13, None] == 0) & (attrs[drop, 13] > 0)
        color = (attrs[add, 15, None] > 0) & (attrs[add, 16, None] == 0) & (attrs[drop, 16] > 0)
        incoming, old = np.nonzero(numeric | color)
        if not len(incoming):
            continue
        incoming, old = add[incoming], drop[old]
        scores = reranker[q, incoming]-reranker[q, old]
        local_ids = {item: j for j, item in enumerate(items[q])}
        # Require both products to have v30 scores and agreement near its cutoff.
        a = np.array([local_ids.get(candidates[i], -1) for i in incoming])
        b = np.array([local_ids.get(candidates[i], -1) for i in old])
        allowed = (a >= 0) & (b >= 0) & (prior[q, a] > -1000) & (prior[q, b] > -1000)
        allowed &= (prior[q, a]-prior[q, b] >= -.12) & (scores > 0)
        if allowed.any():
            best = np.where(allowed, scores, -np.inf).argmax()
            result[q, current[old[best]].argmax()] = candidates[incoming[best]]
    return result


def main():
    items, gold, qids, cases = baseline()
    with np.load(OUT / "ranker_oof.npz") as saved:
        if not np.array_equal(qids, saved["qids"]):
            raise ValueError("The attribute residual requires aligned OOF predictions")
        pool, ranker = saved["pool"], saved["lambdarank"]
    with np.load(OUT / "ranker_features.npz") as saved:
        if not np.array_equal(pool, saved["pool"]):
            raise ValueError("The attribute features use a different pool")
        features = saved["features"]
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, query_results = [], []
    name = "explicit_attribute_residual"
    for split, (known, anchor, original_score) in cases.items():
        original = ranks_of(anchor, gold)
        revised = recover(items, pool, features, ranker, anchor, known, original_score)
        rank = ranks_of(revised, gold)
        row = describe(name, rank, 10, original, split, "validation", "python attribute_residual.py",
                       candidate_hit=(ranks_of(pool, gold) <= pool.shape[1]) | (original <= 10))
        row["folds"] = [changes(rank[h], original[h])["delta_hits"] for _, h in folds]
        row["swaps"] = int((anchor != revised).any(1).sum())
        logs.append(row)
        print(split, "swaps", row["swaps"], "new/lost", row["new_hits"], row["lost_hits"],
              "local", row["r10"], "folds", row["folds"], flush=True)
        query_results.extend(zip((name,)*len(qids), (split,)*len(qids), qids, original, rank))
    with ERRORS.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        with ERRORS.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerows(row for row in reader if row[0] != name)
            writer.writerows((model, split, qid, int(old <= 10), int(new <= 10),
                              int(old > 10 and new <= 10), int(old <= 10 and new > 10), "", "",
                              "", "", int(new) if new <= 10 else "")
                             for model, split, qid, old, new in query_results)
    ERRORS.with_suffix(".tmp").replace(ERRORS)
    update_experiments(logs)
    (OUT / "attribute_residual_metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
