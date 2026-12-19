"""Select an entire top ten from the new address-expanded ranking and calibrated relevance scores."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from boundary_posterior import OUT as V72
from competitive_query_ensemble import normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from full_slate_address_ranker import OUT as V93
from independent_reference_cascade import OUT as V82
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v95_address_posterior_portfolio")
COMMAND = "cache/context-env/Scripts/python.exe -B address_posterior_portfolio.py"


def order(items, neural, incumbent_pool, incumbent_probs, anchor, method):
    first = normalize(scatter(items, incumbent_pool, incumbent_probs))
    second = ranked_probability(neural, .90)
    if method == "two_rankers":
        p = .58*first+.42*second
    else:
        weight = np.broadcast_to(np.geomspace(1., .30, anchor.shape[1]), anchor.shape)
        historical = normalize(scatter(items, anchor, weight))
        p = .52*first+.39*second+.09*historical
    positions = np.argsort(-np.where(items >= 0, p, -np.inf), axis=1, kind="stable")
    return np.take_along_axis(items, positions, axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, _ = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, payload = [], [], {"qids": qids}
    with np.load(V93 / "predictions.npz") as v93, np.load(V72 / "predictions.npz") as v72, \
         np.load(V82 / "predictions.npz") as v82, np.load(V68 / "predictions.npz") as v68:
        if not all(np.array_equal(z["qids"], qids) for z in (v68, v72, v82, v93)):
            raise ValueError("Full-set posterior archives use different held queries")
        for view in PARTITIONS:
            items, neural = (v93[f"{view}_expanded_slate_{k}"] for k in ("pool", "scores"))
            old, scores = (v72[f"{view}_{k}"] for k in ("pool", "scores"))
            anchor = v82[f"{view}_v82_combined"]
            before = ranks_of(anchor, gold)
            champ = ranks_of(v68[f"{view}_v68_reference_only_pool"], gold)
            cover = (items == gold[:, None]).any(1)
            for method in ("two_rankers", "anchored_prior"):
                result = order(items, neural, old, scores, anchor, method)
                rank = ranks_of(result, gold)
                key = "v95_"+method
                record = describe(key, rank, result.shape[1], before, view, "validation", COMMAND, candidate_hit=cover)
                record.update(baseline_version="v82", candidate_union_oracle=float(cover.mean()),
                              delta_hits_vs_v68=changes(rank, champ)["delta_hits"],
                              folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                              changed_sets=int((~(result[:, :10, None] == anchor[:, None]).any(2).all(1)).sum()))
                logs.append(record)
                comparisons.append((key, view, qids, before, rank))
                payload[f"{view}_{key}"] = result
                print(view, key, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"],
                      "changed sets", record["changed_sets"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **payload)
    append_errors(comparisons)
    update_experiments(logs)


if __name__ == "__main__":
    main()
