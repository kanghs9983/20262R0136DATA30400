"""Fit product-grouped CPU rankers and test one guarded unindexed exchange."""

import csv
import json
import time
from collections import Counter

import numpy as np
from lightgbm import LGBMClassifier, LGBMRanker
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from attribute_ranker import pair_features, product_evidence, review_evidence
from lexical_residual import OUT, validation
from retrieval_audit import (ERRORS, FUSION_WEIGHTS, baseline, changes, describe, ranks_of,
                             retrieve_paths, update_experiments)


def catalog_attributes(catalog):
    products = [product_evidence(row) for row in catalog]
    counts = Counter(term for product in products for term in product[0])
    idf = {term: np.log1p((len(products)-df+.5)/(df+.5)) for term, df in counts.items()}
    title_weight = np.array([sum(idf[t] for t in product[0]) for product in products])
    return products, idf, title_weight


def features(pool, sources, catalog, rows, original, *, attributes=None, attribute_mask=None):
    names = [*FUSION_WEIGHTS, "title", "store", "description", "features",
             "bm25_review_rrf", "char_review_max", "word_12"]
    blocks = []
    for name in names:
        ranks, scores, _ = sources[name]
        raw = np.zeros((*pool.shape, 2), dtype=np.float32)
        for q, (rank, score) in enumerate(zip(ranks, scores)):
            lookup = {item: j for j, item in enumerate(rank)}
            positions = np.array([lookup.get(item, -1) for item in pool[q]])
            seen = positions >= 0
            raw[q, seen, 0] = 1/(10+positions[seen])
            raw[q, seen, 1] = score[positions[seen]]
        blocks.append(raw)
    in_original = np.empty(pool.shape, dtype=np.float32)
    for q in range(len(pool)):
        in_original[q] = np.isin(pool[q], original[q])
    blocks.extend((in_original[..., None], np.broadcast_to(
        (1/(10+np.arange(pool.shape[1])))[None, :, None], (*pool.shape, 1))))
    products, idf, title_weight = catalog_attributes(catalog) if attributes is None else attributes
    attrs = np.full((*pool.shape, 17), np.nan, dtype=np.float32)
    for q, row in enumerate(rows):
        review = review_evidence(row)
        if attribute_mask is None:
            attrs[q] = [pair_features(review, products[item], idf, title_weight[item]) for item in pool[q]]
        else:
            selected = attribute_mask[q]
            attrs[q, selected] = [pair_features(review, products[item], idf, title_weight[item]) for item in pool[q, selected]]
    return np.concatenate((*blocks, attrs), axis=-1, dtype=np.float32)


def fit_listwise(matrix, target, fit, held):
    x = matrix[fit]
    labels = target[fit].argmax(1)
    center = x.mean((0, 1))
    scale = x.std((0, 1)).clip(min=.001)
    x = np.clip((x-center)/scale, -8., 8.)
    rows = np.arange(len(fit))
    flattened = x.reshape(-1, x.shape[-1])

    def objective(weight):
        logits = (flattened @ weight.astype(np.float32)).reshape(x.shape[:2])
        norm = logsumexp(logits, axis=1)
        error = np.exp(logits-norm[:, None])
        error[rows, labels] -= 1
        loss = (norm-logits[rows, labels]).mean()+.01*(weight @ weight)
        gradient = (error.ravel() @ flattened)/len(fit)+.02*weight
        return float(loss), gradient.astype(np.float64)

    with threadpool_limits(limits=4):
        started = time.perf_counter()
        result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 70, "ftol": 1e-7})
        train_time = time.perf_counter()-started
        started = time.perf_counter()
        score = np.clip((matrix[held]-center)/scale, -8., 8.) @ result.x.astype(np.float32)
        inference_time = time.perf_counter()-started
    return score, train_time, inference_time


def rank_models(x, pool, gold):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    target = pool == gold[:, None]
    params = dict(n_estimators=125, learning_rate=.055, num_leaves=23, min_child_samples=55,
                  n_jobs=5, random_state=42, verbosity=-1, deterministic=True, force_col_wise=True)
    outputs = {name: np.empty(pool.shape, dtype=np.float32)
               for name in ("binary", "lambdarank", "lambda_without_attributes", "listwise_softmax")}
    times = {name: {"train_seconds": 0., "inference_seconds": 0.} for name in outputs}
    for fold, (fit, held) in enumerate(folds, 1):
        # Keep each query's entire natural candidate set, including tail negatives.
        ranked_fit = fit[target[fit].any(1)]
        matrices = (x, x, x[:, :, :-17])
        models = (LGBMClassifier(**params), LGBMRanker(**params, lambdarank_truncation_level=12),
                  LGBMRanker(**params, lambdarank_truncation_level=12))
        for (name, output), matrix, model in zip(outputs.items(), matrices, models):
            started = time.perf_counter()
            columns = matrix.shape[-1]
            fit_rows = fit if name == "binary" else ranked_fit
            group = {} if name == "binary" else {"group": [pool.shape[1]]*len(fit_rows)}
            model.fit(matrix[fit_rows].reshape(-1, columns), target[fit_rows].ravel().astype(np.int8), **group)
            times[name]["train_seconds"] += time.perf_counter()-started
            started = time.perf_counter()
            output[held] = model.booster_.predict(matrix[held].reshape(-1, columns),
                                                 raw_score=True).reshape(len(held), -1)
            times[name]["inference_seconds"] += time.perf_counter()-started
        listwise, fit_time, score_time = fit_listwise(x, target, ranked_fit, held)
        outputs["listwise_softmax"][held] = listwise
        times["listwise_softmax"]["train_seconds"] += fit_time
        times["listwise_softmax"]["inference_seconds"] += score_time
        print("Product fold", fold, flush=True)
    return folds, outputs, times


def normalize(score):
    ordered = np.sort(score, axis=1)
    return (score-ordered[:, -1:])/np.maximum(ordered[:, -1:]-ordered[:, -30:-29], .05)


def swap(pool, anchor, known, incoming_scores, support_scores, threshold, minimum_score=-np.inf,
         protected=None):
    after = anchor.copy()
    for q, row in enumerate(anchor):
        choices = pool[q]
        available = ~known[choices] & np.isfinite(incoming_scores[q])
        inside = (choices[:, None] == row[None, :]).any(1)
        unprotected = np.ones(len(choices), dtype=bool) if protected is None else ~protected[q]
        # Only replace a v30 entry that the new models could score.
        outsiders = np.flatnonzero(available & ~inside)
        incumbents = np.flatnonzero(available & inside & unprotected)
        if not len(incumbents) or not len(outsiders):
            continue
        add = outsiders[np.argmax(incoming_scores[q, outsiders])]
        drop = incumbents[np.argmin(incoming_scores[q, incumbents])]
        gap = incoming_scores[q, add]-incoming_scores[q, drop]
        if (gap >= threshold and incoming_scores[q, add] >= minimum_score
                and support_scores[q, add] >= support_scores[q, drop]):
            slot = np.flatnonzero(row == choices[drop])[0]
            after[q, slot] = choices[add]
    return after


def main():
    items, gold, qids, cases = baseline()
    sources = retrieve_paths(qids)
    with np.load(OUT / "fusion.npz") as data:
        if not np.array_equal(qids, data["qids"]):
            raise ValueError("Candidate pool query order mismatch")
        pool = data["retained_300"]
    path = OUT / "ranker_features.npz"
    if path.exists():
        with np.load(path) as data:
            if not np.array_equal(pool, data["pool"]):
                raise ValueError("Ranker feature cache belongs to another pool")
            x, feature_time = data["features"], float(data["seconds"])
    else:
        start = time.perf_counter()
        catalog, _, _, rows, ids = validation()
        if not np.array_equal(ids, qids):
            raise ValueError("Attribute rows differ from the feature cache")
        x = features(pool, sources, catalog, rows, items)
        feature_time = time.perf_counter()-start
        np.savez_compressed(path, pool=pool, features=x, seconds=feature_time)
        print("Saved ranker features", x.shape, round(feature_time, 1), "s", flush=True)
    folds, scores, times = rank_models(x, pool, gold)
    np.savez_compressed(OUT / "ranker_oof.npz", pool=pool, qids=qids, **scores)
    logs, query_rows = [], []
    ordered = {name: np.take_along_axis(pool, np.lexsort((pool, -score), axis=1), axis=1)
               for name, score in scores.items()}
    no_attribute_ranks = ranks_of(ordered["lambda_without_attributes"], gold)
    binary = normalize(scores["binary"])
    lambda_rank = normalize(scores["lambdarank"])
    no_attributes = normalize(scores["lambda_without_attributes"])
    listwise = normalize(scores["listwise_softmax"])
    pool_rank = ranks_of(pool, gold)
    for partition, (known, anchor, baseline_scores) in cases.items():
        before = ranks_of(anchor, gold)
        protected = np.zeros(pool.shape, dtype=bool)
        original_score = np.full(pool.shape, -np.inf, dtype=np.float32)
        for q, (legacy, score) in enumerate(zip(items, baseline_scores)):
            protected[q] = np.isin(pool[q], legacy[(score > -1000) & (score >= score.max()-.25)])
            left, right = np.nonzero(pool[q, :, None] == legacy[None, :])
            original_score[q, left] = np.where(score[right] > -1000, score[right], -np.inf)
        # Fixed guards allow independent rankers to corroborate an exchange.
        variants = ordered | {"binary_residual": swap(pool, anchor, known, binary, lambda_rank, .30),
                              "lambda_residual": swap(pool, anchor, known, lambda_rank, binary, .30),
                              "consensus_residual": swap(pool, anchor, known, (binary+lambda_rank)/2,
                                                         no_attributes, .35),
                              "high_confidence_residual": swap(pool, anchor, known, (binary+lambda_rank)/2,
                                                               listwise, .35, minimum_score=-.12),
                              "v30_guarded_residual": swap(pool, anchor, known, (binary+lambda_rank)/2,
                                                           listwise, .35, minimum_score=-.12, protected=protected),
                              "v30_blended_residual": swap(pool, anchor, known,
                                                           .8*original_score+.1*(binary+lambda_rank),
                                                           listwise, .16, protected=protected)}
        for name, result in variants.items():
            rank = ranks_of(result, gold)
            record = describe(name, rank, result.shape[1], before, partition, "validation",
                              "python retrieval_ranker.py",
                              candidate_hit=(pool_rank <= pool.shape[1]) | (before <= 10)
                              if name.endswith("_residual") else None)
            record.update(feature_seconds=feature_time, **times.get(name, {}),
                          folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
            if name == "lambdarank":
                difference = changes(rank, no_attribute_ranks)
                record.update({f"attribute_ablation_{key}": value for key, value in difference.items()})
            logs.append(record)
            if name.endswith("_residual"):
                print(partition, name, "hits", int((rank <= 10).sum()), "new", record["new_hits"],
                      "lost", record["lost_hits"], "folds", record["folds"], flush=True)
            query_rows.extend(zip((name,)*len(qids), (partition,)*len(qids), qids, before, rank))
    # Keep the retrieval diagnostics and update the appended query-level rows idempotently.
    with ERRORS.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        ranker_names = {row["experiment"] for row in logs}
        retained = (row for row in reader if row[0] not in ranker_names)
        with ERRORS.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerow(header)
            writer.writerows(retained)
            writer.writerows((model, split, qid, int(old <= 10), int(new <= 10),
                              int(old > 10 and new <= 10), int(old <= 10 and new > 10), "", "",
                              "", "", int(new) if new < np.iinfo(np.int32).max else "")
                             for model, split, qid, old, new in query_rows)
    ERRORS.with_suffix(".tmp").replace(ERRORS)
    update_experiments(logs)
    (OUT / "ranker_metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
