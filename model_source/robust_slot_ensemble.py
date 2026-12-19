"""Choose a low-risk incumbent separately from the ensemble's challenger."""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from competitive_query_ensemble import archive_scores
from expanded_candidate_union import append_errors
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v65_robust_slots")
V56 = Path("outputs/v56_portable_review_consensus/predictions.npz")
COMMAND = "python -B robust_slot_ensemble.py"


def choose(anchor, parent, known, pool, expert, margin):
    new = anchor.copy()
    family = np.stack((.78*expert[..., 0]+.22*expert[..., 1], expert[..., 2], .80*expert[..., 3]), axis=2)
    strongest = family.max(2)
    agreement = np.median(family, axis=2)
    for q in np.flatnonzero((anchor == parent).all(1)):
        items = pool[q]
        member = items[:, None] == anchor[q, None, :]
        a = np.flatnonzero((items >= 0) & ~member.any(1) & (agreement[q] >= .012))
        b = np.flatnonzero(member[:, 5:].any(1) & (strongest[q] <= .055)
                           & (family[q, :, 0] > 0) & (family[q, :, 1] > 0))
        if not len(a) or not len(b):
            continue
        x, y = np.meshgrid(a, b)
        lower = agreement[q, x] - strongest[q, y]
        votes = (family[q, x] > family[q, y]).sum(2)
        acceptable = (known[items[x]] == known[items[y]]) & (lower >= margin) & (votes >= 2)
        if acceptable.any():
            best = np.unravel_index(np.where(acceptable, lower, -np.inf).argmax(), lower.shape)
            new[q, member[y[best]].argmax()] = items[x[best]]
    return new


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, base = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    comparisons, logs, payload = [], [], {"qids": qids}
    with np.load(V56) as z:
        if not np.array_equal(z["qids"], qids):
            raise ValueError("The slot risk archive uses a different product split")
        for part in PARTITIONS:
            started = time.perf_counter()
            anchor, parent, known = z[f"{part}_v56_strong_view"], base[f"{part}_anchor"], base[f"{part}_known"]
            slate = dict(base)
            slate[f"{part}_anchor"] = anchor
            pool, _, expert = archive_scores(gold, qids, slate, part)
            before = ranks_of(anchor, gold)
            covered = (pool == gold[:, None]).any(1) | (before <= 10)
            for method, threshold in (("conservative", .006), ("moderate", .003)):
                result = choose(anchor, parent, known, pool, expert, threshold)
                if not np.array_equal(known[anchor], known[result]) or not np.array_equal(anchor[:, :5], result[:, :5]):
                    raise ValueError("The slot-risk ensemble changed a protected position")
                rank = ranks_of(result, gold)
                key = "v65_"+method
                row = describe(key, rank, 10, before, part, "validation", COMMAND, candidate_hit=covered)
                row.update(baseline_version="v56", candidate_union_oracle=float(covered.mean()),
                           swaps=int((result != anchor).any(1).sum()), inference_seconds=time.perf_counter()-started,
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                comparisons.append((key, part, qids, before, rank))
                payload[f"{part}_{key}"] = result
                print(part, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "swaps", row["swaps"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **payload)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


if __name__ == "__main__":
    main()
