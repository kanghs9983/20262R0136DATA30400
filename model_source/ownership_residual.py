"""Test bounded cross-query evidence using only predictions from the same held fold."""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from cold_ranking import normalized
from indexed_phrase_residual import REFERENCE, ref_logits
from retrieval_audit import baseline, changes, describe, ranks_of

OUT = Path("outputs/v32_ownership")


def expert_scores(items, known, cold, ref_pool, ends, ref_base, ref_paired):
    raw = np.full(items.shape, -np.inf, np.float32)
    for q, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
        ids = ref_pool[lo:hi]
        if not len(ids):
            continue
        pos = np.searchsorted(ids, items[q]).clip(max=len(ids)-1)
        hit = ids[pos] == items[q]
        at = lo+pos[hit]
        raw[q, hit] = (ref_logits(ref_base[at])+ref_logits(ref_paired[at]))/2
    warm_support = normalized(items, np.where(np.isfinite(raw), raw, -1e4), np.isfinite(raw))
    cold_support = normalized(items, cold, cold > -1000)
    eligible = np.where(known[items], np.isfinite(raw), cold > -1000)
    return np.where(eligible, np.where(known[items], warm_support, cold_support), -np.inf)


def assign(items, anchor, scores, support, catalog_size):
    best = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    leading, second = np.take_along_axis(scores, best, axis=1).T
    q = np.arange(len(items))
    chosen = items[q, best[:, 0]]
    confirm = (leading >= .70) & (leading >= 4*second)
    confirm &= (anchor == chosen[:, None]).any(1) & (support[q, best[:, 0]] >= -.02)
    strong = np.flatnonzero(confirm)
    # A product can receive competing claims. Use the most confident source query.
    ordered = strong[np.argsort(-leading[strong], kind="stable")]
    _, earliest = np.unique(chosen[ordered], return_index=True)
    first = ordered[earliest]
    owner = np.full(catalog_size, -1, np.int32)
    owner[chosen[first]] = first
    return owner, chosen, confirm


def change(items, anchor, known, scores, support, assignments, margin):
    result = anchor.copy()
    for q in range(len(items)):
        current = items[q, :, None] == anchor[q, None, :]
        possible = np.isfinite(support[q])
        other_owner = assignments[items[q]] >= 0
        other_owner &= assignments[items[q]] != q
        replace = possible & other_owner & current.any(1) & (scores[q] <= .04)
        challengers = np.flatnonzero(possible & ~current.any(1) & ~other_owner & (scores[q] >= .005))
        incumbents = np.flatnonzero(replace)
        if not len(challengers) or not len(incumbents):
            continue
        a, b = np.meshgrid(challengers, incumbents)
        valid = known[items[q, a]] == known[items[q, b]]
        valid &= (scores[q, a] >= .60*scores[q, b]) & (support[q, a] >= support[q, b]-margin)
        if valid.any():
            quality = support[q, a]-support[q, b]+np.log(scores[q, a]/scores[q, b].clip(min=1e-6))
            best = np.unravel_index(np.where(valid, quality, -np.inf).argmax(), quality.shape)
            result[q, current[b[best]].argmax()] = items[q, a[best]]
    return result


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, qids, cases = baseline()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, out = [], {"qids": qids}
    with np.load(REFERENCE) as ref, np.load("outputs/v22_metadata_allocation/oof_scores.npz") as joint:
        for cache in (ref, joint):
            if not np.array_equal(items, cache["items"]) or not np.array_equal(gold, cache["gold"]):
                raise ValueError("Existing reference scores use another validation split")
        for name, (known, anchor, cold) in cases.items():
            p = joint[f"{name}_joint"]
            evidence = expert_scores(items, known, cold, *(ref[f"{name}_{key}"] for key in
                                                           ("pool", "ends", "base", "paired")))
            before = ranks_of(anchor, gold)
            out[f"{name}_before"] = before
            for margin in (.10, .25):
                after = anchor.copy()
                claims = precise = 0
                for _, held in folds:
                    args = items[held], anchor[held], p[held], evidence[held]
                    ownership, choice, confirm = assign(*args, len(known))
                    claims += int(confirm.sum())
                    precise += int((confirm & (choice == gold[held])).sum())
                    after[held] = change(args[0], args[1], known, args[2], args[3], ownership, margin)
                rank = ranks_of(after, gold)
                key = f"ownership_margin_{margin:.2f}"
                record = describe(key, rank, 10, before, name, "validation", "python ownership_residual.py",
                                  candidate_hit=(items == gold[:, None]).any(1) | (before <= 10))
                record.update(swaps=int((anchor != after).any(1).sum()), accepted_claims=claims, correct_claims=precise,
                              inference_seconds=time.perf_counter()-started,
                              folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(record)
                out[f"{name}_{key}"] = rank
                print(name, key, "claims", precise, "/", claims, "swaps", record["swaps"],
                      "new/lost", record["new_hits"], record["lost_hits"], "folds", record["folds"], flush=True)
    np.savez_compressed(OUT / "query_ranks.npz", **out)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
