"""Learn absolute relevance across indexed, unindexed and current top-ten candidates."""

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from competitive_query_ensemble import scatter
from expanded_candidate_union import append_errors
from indexed_coverage_reranker import MEMORY, feature_set
from indexed_phrase_residual import OUT as V32
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v72_boundary_posterior")
V31 = Path("outputs/v31_lexical_residual")
COMMAND = "python -B boundary_posterior.py"
POLICIES = {"one_guarded": (1, 5, .026), "three_active": (3, 3, .013)}


def align(pool, items, matrix):
    width = matrix.shape[-1]
    result = np.full((*pool.shape, width), np.nan, np.float32)
    for q, (row, origin) in enumerate(zip(pool, items, strict=True)):
        lookup = {item: index for index, item in enumerate(origin) if item >= 0}
        positions = np.array([lookup.get(item, -1) for item in row])
        available = positions >= 0
        result[q, available] = matrix[q, positions[available]]
    return result


def assemble(view, anchor, original, retained, raw_catalog, known, phrase, cross, *, memory_data=None):
    if memory_data is None:
        with np.load(MEMORY[view]) as z:
            ref, ends, memory = (z[k] for k in ("pool", "ends", "x"))
    else:
        ref, ends, memory = memory_data
    ref_pool, ref_x = feature_set(ref, ends, memory, *(phrase[f"{view}_{k}"] for k in ("pool", "ends", "x")))
    # Use separate recall routes and retain the entire incumbent set.
    slates = []
    for q, (anchor_row, art, lex, indexed) in enumerate(zip(anchor, original, retained, ref_pool, strict=True)):
        top = np.argsort(-np.where(indexed >= 0, ref_x[q, :, 0], -np.inf), kind="stable")[:18]
        scores = cross[q]
        cross_top = np.argsort(-scores, kind="stable")[:20]
        proposed = np.r_[anchor_row, art[:42], lex[:60], indexed[top], art[cross_top[np.isfinite(scores[cross_top])]]]
        proposed = proposed[proposed >= 0]
        _, first = np.unique(proposed, return_index=True)
        slates.append(proposed[np.sort(first)])
    pool = np.full((len(slates), max(map(len, slates))), -1, np.int32)
    for q, row in enumerate(slates):
        pool[q, :len(row)] = row
    lexical = align(pool, retained, raw_catalog)
    review = align(pool, ref_pool, ref_x)
    catalog_score = scatter(pool, original, cross, -np.inf)
    original_rank = scatter(pool, original, np.broadcast_to(np.arange(1,original.shape[1]+1), original.shape), np.nan)
    group = (pool >= 0) & known[pool.clip(min=0)]
    position = (pool[..., None] == anchor[:, None, :]).argmax(2)+1
    position[~(pool[..., None] == anchor[:, None, :]).any(2)] = 11
    prior = [np.log1p(position), np.log1p(original_rank), group.astype(np.float32)]
    count = group.sum(1, keepdims=True)
    prior.append(np.broadcast_to(count, pool.shape))
    for eligible in (group, (pool >= 0) & ~group):
        maximum = np.where(eligible, catalog_score, -np.inf).max(1)
        maximum[~np.isfinite(maximum)] = 0
        prior.append(np.where(np.isfinite(catalog_score) & eligible, catalog_score-maximum[:, None], np.nan))
    prior.append(np.where(np.isfinite(catalog_score), catalog_score, np.nan))
    features = np.concatenate((lexical, review, np.stack(prior, axis=2)), axis=2, dtype=np.float32)
    return pool, features


def train(cases, gold, fit, held):
    features, target, weights = [], [], []
    for pool, x, anchor, _ in cases.values():
        items = pool[fit]
        eligible = (items >= 0) & ~np.isin(items, gold[held])
        hit = items == gold[fit, None]
        position = ranks_of(anchor[fit], gold[fit])
        cost = np.where(position <= 4, .55, 1.40)
        inside = (items[..., None] == anchor[fit, None, :]).any(2)
        training_weight = np.where(inside | hit, 1., .75)*cost[:, None]
        features.append(x[fit][eligible])
        target.append(hit[eligible])
        weights.append(training_weight[eligible])
    return LGBMClassifier(n_estimators=240, learning_rate=.033, num_leaves=23, min_child_samples=65,
                          colsample_bytree=.78, reg_lambda=17, random_state=7201, verbosity=-1, n_jobs=6).fit(
        np.concatenate(features), np.concatenate(target), sample_weight=np.concatenate(weights)).booster_


def adjust(anchor, pool, score, method):
    bound, keep, margin = POLICIES[method]
    result = anchor.copy()
    for q, row in enumerate(pool):
        placement = row[:, None] == anchor[q]
        outsiders = np.flatnonzero((row >= 0) & ~placement.any(1))
        residents = np.flatnonzero(placement[:, keep:].any(1))
        ranked = outsiders[np.argsort(-score[q, outsiders], kind="stable")[:bound]]
        weakest = residents[np.argsort(score[q, residents], kind="stable")[:bound]]
        for new, old in zip(ranked, weakest):
            confidence = score[q, new]-score[q, old]
            if confidence < margin or score[q, new] < .035:
                break
            result[q, placement[old].argmax()] = row[new]
    return result


def validation_cases(gold, qids, data):
    original, retained = data["original"], data["retained"]
    cases = {}
    with np.load(V68 / "predictions.npz") as anchor, np.load(V32 / "features.npz") as refs, \
         np.load(V31 / "ranker_features.npz") as catalog, np.load("outputs/v59_counterfactual_swap/valid_cross.npz") as extended, \
         np.load("outputs/v30_evidence_cross_encoder/valid_scores.npz") as prior:
        if (not all(np.array_equal(z["qids"], qids) for z in (anchor, refs, extended))
                or not all(np.array_equal(z["items"], original) for z in (extended, prior))
                or not np.array_equal(retained, catalog["pool"]) or not np.array_equal(gold, prior["gold"])):
            raise ValueError("Heterogeneous feature caches use a different held split")
        raw_score = np.where(extended["mask"], extended["scores"], np.where(prior["selected"], prior["scores"], -np.inf))
        raw_catalog = catalog["features"]
        for view in PARTITIONS:
            base = anchor[f"{view}_v68_reference_only_pool"]
            known = data[f"{view}_known"]
            pool, x = assemble(view, base, original, retained, raw_catalog, known, refs, raw_score)
            cases[view] = pool, x, base, known
    return cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    cases = validation_cases(gold, qids, data)

    folds = list(GroupKFold(4).split(gold, groups=gold))
    probabilities = {name: np.zeros(row[0].shape, np.float32) for name, row in cases.items()}
    train_seconds = 0.
    for n, (fit, held) in enumerate(folds, 1):
        start = time.perf_counter()
        model = train(cases, gold, fit, held)
        train_seconds += time.perf_counter()-start
        for name, (pool, x, *_) in cases.items():
            logits = model.predict(x[held].reshape(-1, x.shape[-1]), num_threads=6).reshape(pool[held].shape)
            probabilities[name][held] = np.where(pool[held] >= 0, logits, 0.)
        print("v72 product fold", n, "/", len(folds), flush=True)

    logs, diffs, predictions = [], [], {"qids": qids}
    for name, (pool, _, anchor, known) in cases.items():
        before = ranks_of(anchor, gold)
        covered = (pool == gold[:, None]).any(1)
        predictions[f"{name}_pool"] = pool
        predictions[f"{name}_scores"] = probabilities[name]
        for method, (limit, keep, _) in POLICIES.items():
            start = time.perf_counter()
            result = adjust(anchor, pool, probabilities[name], method)
            if not np.array_equal(result[:, :keep], anchor[:, :keep]) or (result != anchor).sum(1).max() > limit:
                raise ValueError("Boundary posterior changed a protected product")
            rank = ranks_of(result, gold)
            key = "v72_"+method
            entry = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=covered)
            entry.update(baseline_version="v68", candidate_union_oracle=float(covered.mean()),
                         train_seconds=train_seconds, inference_seconds=time.perf_counter()-start,
                         swaps=int((result != anchor).sum()),
                         folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                         indexed_delta_hits=changes(rank[known[gold]], before[known[gold]])["delta_hits"],
                         unindexed_delta_hits=changes(rank[~known[gold]], before[~known[gold]])["delta_hits"])
            logs.append(entry)
            diffs.append((key, name, qids, before, rank))
            predictions[f"{name}_{key}"] = result
            print(name, method, f"{entry['r10']:.5f}", "new/lost", entry["new_hits"], entry["lost_hits"],
                  "indexed/cold", entry["indexed_delta_hits"], entry["unindexed_delta_hits"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(diffs)
    update_experiments(logs)


if __name__ == "__main__":
    main()
