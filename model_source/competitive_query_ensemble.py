"""Use soft product competition to combine archived query–product posteriors."""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from expanded_candidate_union import append_errors
from indexed_phrase_residual import OUT as V32
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v51_competitive_ensemble")


def join_rows(retained, anchor, reference, ends):
    rows = []
    for q, (low, high) in enumerate(zip(ends[:-1], ends[1:])):
        items = np.r_[retained[q], anchor[q], reference[low:high]]
        _, first = np.unique(items, return_index=True)
        rows.append(items[np.sort(first)])
    union = np.full((len(rows), max(map(len, rows))), -1, np.int32)
    for q, items in enumerate(rows):
        union[q, :len(items)] = items
    return union


def scatter(pool, items, values, missing=0.):
    aligned = np.full(pool.shape, missing, dtype=np.float64)
    for q, (row, ids) in enumerate(zip(pool, items, strict=True)):
        mapping = {item: i for i, item in enumerate(ids) if item >= 0}
        positions = np.fromiter((mapping.get(item, -1) for item in row), dtype=np.int32, count=len(row))
        available = positions >= 0
        aligned[q, available] = values[q, positions[available]]
    return aligned


def normalize(values):
    return values/np.maximum(values.sum(1, keepdims=True), 1e-12)


def ranked_probability(scores, temperature):
    finite = np.isfinite(scores)
    high = np.where(finite, scores, -1e4).max(1, keepdims=True)
    return normalize(np.where(finite, np.exp(np.minimum((scores-high)/temperature, 0.)), 0.))


def archive_scores(gold, qids, data, name):
    original, retained, anchor = data["original"], data["retained"], data[f"{name}_anchor"]
    with np.load(V32 / "features.npz") as phrases, np.load(V32 / "oof_scores.npz") as indexed:
        if not all(np.array_equal(d["qids"], qids) for d in (phrases, indexed)):
            raise ValueError("Indexed score provenance conflicts with the query IDs")
        reference, ends = (phrases[f"{name}_{k}"] for k in ("pool", "ends"))
        union = join_rows(retained, anchor, reference, ends)
        warm = np.zeros(union.shape, np.float64)
        reference_scores = indexed[name]
        for q, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
            rank = dict(zip(reference[lo:hi], reference_scores[lo:hi], strict=True))
            warm[q] = [rank.get(j, 0.) for j in union[q]]
    with np.load("outputs/v22_metadata_allocation/oof_scores.npz") as early, np.load("outputs/v29_slot_rebalance/oof_scores.npz") as joint:
        if not all(np.array_equal(d["gold"], gold) and np.array_equal(d["items"], original) for d in (early, joint)):
            raise ValueError("Joint score artifacts use a different original shortlist")
        v22 = scatter(union, original, early[f"{name}_joint"])
        v29 = scatter(union, original, joint[name])
    with np.load("outputs/v30_evidence_cross_encoder/valid_scores.npz") as raw, np.load("outputs/v31_lexical_residual/expanded_cross.npz") as wide:
        if not np.array_equal(raw["items"], original) or not np.array_equal(wide["qids"], qids):
            raise ValueError("Cross-encoder candidates use a different shortlist")
        cross = np.where(wide["additional"], wide["scores"], np.where(raw["selected"], raw["scores"], -np.inf))
        cross = scatter(union, original, cross, -np.inf)
    with np.load("outputs/v42_ensemble_oracle/posterior_predictions.npz") as saved:
        if not np.array_equal(saved["qids"], qids) or not np.array_equal(saved["pool"], retained):
            raise ValueError("Held-out posterior predictions use another shortlist")
        lexical = scatter(union, retained, saved["v42_augmented_posterior"])

    v22, v29, warm, lexical = map(normalize, (v22, v29, warm, lexical))
    cross = ranked_probability(cross, .85)
    anchor_strength = np.broadcast_to(np.geomspace(1., .12, anchor.shape[1]), anchor.shape)
    incumbent = normalize(scatter(union, anchor, anchor_strength))
    # The indexed and cross-encoder experts have complementary candidate coverage.
    warmth = (v22 * data[f"{name}_known"][union.clip(min=0)]).sum(1, keepdims=True)
    specialized = normalize(warm*warmth + cross*(1-warmth))
    prior = normalize(.43*v22+.17*v29+.23*specialized+.09*lexical+.08*incumbent)
    evidence = np.stack((v22, v29, specialized, lexical, incumbent), axis=2)
    return union, prior, evidence


def compete(items, prior, catalog_size, duplicate_floor=.10, steps=18):
    """Cavity messages with a private unmatched state and repeatable product occupancy."""
    active = items >= 0
    rows, cols = np.nonzero(active)
    products = items[active]
    edge = prior[active]
    factor = np.ones(len(edge), np.float64)
    # A bounded null mass gives incomplete candidate lists a private exit.
    null = .055
    for _ in range(steps):
        row_total = np.bincount(rows, weights=edge*factor, minlength=len(items)) + null
        cavity = edge / np.maximum(row_total[rows] + edge*(1-factor), 1e-12)
        log_no_claim = np.log1p(-np.clip(cavity, 0., 1-1e-9))
        all_neighbors = np.bincount(products, weights=log_no_claim, minlength=catalog_size)
        other_neighbors = all_neighbors[products]-log_no_claim
        update = duplicate_floor+(1-duplicate_floor)*np.exp(np.minimum(other_neighbors, 0.))
        factor = .5*factor+.5*update
    multiplier = np.zeros(prior.shape, np.float64)
    multiplier[rows, cols] = factor
    unnormalized = prior*multiplier
    posterior = unnormalized/(unnormalized.sum(1, keepdims=True)+null)
    return posterior, multiplier


def exchange(items, anchor, known, prior, posterior, multiplier, policy):
    final = anchor.copy()
    for q, (pool, chosen) in enumerate(zip(items, anchor, strict=True)):
        match = pool[:, None] == chosen[None, :]
        selected = np.flatnonzero(match[:, 3:].any(1))
        challengers = np.flatnonzero((pool >= 0) & ~match.any(1) & (prior[q] >= .002))
        if not len(selected) or not len(challengers):
            continue
        a, b = np.meshgrid(challengers, selected)
        same = known[pool[a]] == known[pool[b]]
        gain = posterior[q, a]-posterior[q, b]
        edge_pressure = multiplier[q, a]-multiplier[q, b]
        plausible = prior[q, a] >= .55*prior[q, b]
        if policy == "independent":
            good = same & (gain >= .003) & (prior[q, b] <= .055)
        elif policy == "broad":
            good = same & plausible & (gain >= .0015) & (edge_pressure >= .15) & (prior[q, b] <= .07)
        else:
            good = same & plausible & (gain >= .0025) & (edge_pressure >= .27) & (prior[q, b] <= .055)
        if good.any():
            idx = np.unravel_index(np.where(good, gain, -np.inf).argmax(), good.shape)
            final[q, match[b[idx]].argmax()] = pool[a[idx]]
    return final


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons = [], []
    cache = {"qids": qids}
    for name in PARTITIONS:
        started = time.perf_counter()
        anchor, known = data[f"{name}_anchor"], data[f"{name}_known"]
        items, prior, _ = archive_scores(gold, qids, data, name)
        posterior, factor = np.zeros_like(prior), np.zeros_like(prior)
        # A neighbor's held-out prediction can still depend on labels from other folds.
        # Let each validation query hear only neighbors with the same held product fold.
        for _, held in folds:
            posterior[held], factor[held] = compete(items[held], prior[held], len(known))
        control = prior/(prior.sum(1, keepdims=True)+.055)
        before = ranks_of(anchor, gold)
        oracle = (items == gold[:, None]).any(1) | (before <= 10)
        naive_head = np.take_along_axis(items, np.argsort(-prior, axis=1, kind="stable")[:, :10], axis=1)
        competitive_head = np.take_along_axis(items, np.argsort(-posterior, axis=1, kind="stable")[:, :10], axis=1)
        elapsed = time.perf_counter()-started
        cache.update({f"{name}_items": items, f"{name}_prior": prior.astype(np.float32),
                      f"{name}_factor": factor.astype(np.float32), f"{name}_post": posterior.astype(np.float32)})
        for policy in ("independent", "broad", "strict"):
            pred = exchange(items, anchor, known, prior, control if policy == "independent" else posterior, factor, policy)
            if not np.array_equal(known[pred], known[anchor]) or not np.array_equal(pred[:, :3], anchor[:, :3]):
                raise ValueError("Competitive decoding moved a protected slot")
            rank = ranks_of(pred, gold)
            key = f"v51_{policy}"
            row = describe(key, rank, 10, before, name, "validation", "python -B competitive_query_ensemble.py", candidate_hit=oracle)
            row.update(baseline_version="v33", candidate_union_oracle=float(oracle.mean()),
                       naive_ensemble_r10=float((ranks_of(naive_head, gold) <= 10).mean()),
                       competed_ensemble_r10=float((ranks_of(competitive_head, gold) <= 10).mean()),
                       swaps=int((pred != anchor).any(1).sum()), inference_seconds=elapsed,
                       query_product_conflicts=int(((prior >= .01) & (factor < .75)).sum()),
                       folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
            logs.append(row)
            comparisons.append((key, name, qids, before, rank))
            cache[f"{name}_{key}"] = pred
            print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                  "ensemble", f"{row['naive_ensemble_r10']:.5f}", f"{row['competed_ensemble_r10']:.5f}", flush=True)
    np.savez_compressed(OUT / "predictions.npz", **cache)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


if __name__ == "__main__":
    main()
