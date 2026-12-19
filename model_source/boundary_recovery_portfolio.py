"""Combine distinct approved recovery proposals while preserving existing slots on conflicts."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from boundary_posterior import OUT as V72
from expanded_candidate_union import append_errors
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v75_recovery_portfolio")
COMMAND = "python -B boundary_recovery_portfolio.py"
V73 = Path("outputs/v73_evidence_ablation")


def combine(anchor, branches, cap=3, indexed=None):
    result = anchor.copy()
    for q in range(len(anchor)):
        count = 0
        for prediction in branches:
            for slot in np.flatnonzero(prediction[q] != anchor[q]):
                if slot < 3 or result[q, slot] != anchor[q, slot]:
                    continue
                proposed = prediction[q, slot]
                if indexed is not None and not (indexed[proposed] and indexed[anchor[q, slot]]):
                    continue
                if proposed in anchor[q] or proposed in result[q]:
                    continue
                result[q, slot] = proposed
                count += 1
                if count >= cap:
                    break
            if count >= cap:
                break
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, saved = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as v68, np.load(V72 / "predictions.npz") as v72, \
         np.load(V73 / "predictions.npz") as v73:
        if not all(np.array_equal(z["qids"], qids) for z in (v68, v72, v73)):
            raise ValueError("Portfolio branches do not share the same held query IDs")
        for view in PARTITIONS:
            anchor = v68[f"{view}_v68_reference_only_pool"]
            past = v68[f"{view}_v68_omit_v42"]
            guarded = v72[f"{view}_v72_one_guarded"]
            active = v72[f"{view}_v72_three_active"]
            text = v73[f"{view}_v73_shared_passage_control"]
            before = ranks_of(anchor, gold)
            covered = (before <= 10)
            for r in (past, guarded, active, text):
                covered |= (r == gold[:, None]).any(1)
            config = {"conservative": ((past, guarded), None), "active": ((past, active, text), None),
                      "indexed_only": ((past, active, text), data[f"{view}_known"])}
            for method, (branches, indexed) in config.items():
                result = combine(anchor, branches, indexed=indexed)
                rank = ranks_of(result, gold)
                key = "v75_"+method
                row = describe(key, rank, 10, before, view, "validation", COMMAND, candidate_hit=covered)
                row.update(baseline_version="v68", candidate_union_oracle=float(covered.mean()),
                           swaps=int((result != anchor).sum()),
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                comparisons.append((key, view, qids, before, rank))
                saved[f"{view}_{key}"] = result
                print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "folds", row["folds"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **saved)
    append_errors(comparisons)
    update_experiments(logs)


if __name__ == "__main__":
    main()
