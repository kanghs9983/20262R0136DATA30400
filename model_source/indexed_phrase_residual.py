"""Product-grouped reranking with exact multiword overlap across disjoint reviews."""

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.model_selection import GroupKFold

from lexical_residual import DATA, TOKEN
from main import records, words
from retrieval_audit import V04, baseline, changes, describe, ranks_of

OUT = Path("outputs/v32_indexed_phrases")
REFERENCE = Path("outputs/v26_reference_attention/oof_proposals.npz")
VIEWS = {"main": ([3, 4], [0, 1, 2]), "alternate": ([0, 4], [1, 2, 3])}


def subpool(pool, bounds, base, paired, anchor):
    columns, ends = [], [0]
    for q, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        priority = np.arange(lo, hi)
        first = priority[np.argsort(-base[priority], kind="stable")[:28]]
        second = priority[np.argsort(-paired[priority], kind="stable")[:16]]
        current = priority[np.isin(pool[priority], anchor[q])]
        columns.append(np.unique(np.r_[first, second, current]))
        ends.append(ends[-1]+len(columns[-1]))
    return np.concatenate(columns), np.array(ends)


def phrase_pairs(matrix, dates, labels, q_rows, ref_rows, query_view, ref_view):
    result = np.empty((len(ref_rows), 15), np.float32)
    for first in range(0, len(ref_rows), 2048):
        section = slice(first, first+2048)
        left = q_rows[section, None]*5 + query_view
        right = ref_rows[section, None]*5 + ref_view
        q = np.broadcast_to(left[:, :, None], (len(left), 2, 3)).ravel()
        r = np.broadcast_to(right[:, None, :], (len(right), 2, 3)).ravel()
        pairs = matrix[q].multiply(matrix[r])
        cosine = np.asarray(pairs.sum(1)).reshape(-1, 2, 3)
        shared = np.diff(pairs.indptr).reshape(-1, 2, 3)
        distance = np.abs(
            dates[left][:, :, None]-dates[right][:, None, :])
        max_by_query = cosine.max(2)
        max_by_reference = cosine.max(1)
        distinct = (cosine[:, 0, :, None]+cosine[:, 1, None, :])
        distinct[:, np.arange(3), np.arange(3)] = -np.inf
        match = cosine.argmax(2)
        nearest = np.take_along_axis(distance, match[..., None], axis=2).squeeze(2)
        score = np.exp(-distance/365.)
        rating_exact = labels[left][:, :, None] == labels[right][:, None, :]
        features = (cosine.max((1, 2)), cosine.mean((1, 2)), max_by_query.mean(1),
                    max_by_query.min(1), max_by_reference.mean(1), max_by_reference.min(1),
                    distinct.max((1, 2))/2, np.log1p(shared.max((1, 2))),
                    np.log1p(shared.max(2).min(1)), (shared > 0).sum((1, 2)),
                    (cosine*score).max((1, 2)), (cosine*score).max(2).mean(1),
                    np.log1p(nearest).mean(1), score.max(2).mean(1),
                    (cosine*rating_exact).max((1, 2)))
        result[section] = np.column_stack(features)
    return result


def prepare(items, gold, qids, cases):
    labeled = records(DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as data:
        ids = data["item_ids"]
    lookup = {item: i for i, item in enumerate(ids)}
    by_query = {row["query_id"]: i for i, row in enumerate(labeled)}
    by_product = np.full(len(ids), -1, dtype=np.int64)
    for i, row in enumerate(labeled):
        by_product[lookup[row["item_id"]]] = i
    qrows = np.array([by_query[qid] for qid in qids])
    base_labeled = np.ones(len(labeled), dtype=bool)
    base_labeled[qrows] = False
    reviews = [review for row in labeled for review in row["reviews"]]
    vectorizer = HashingVectorizer(ngram_range=(2, 3), token_pattern=TOKEN,
                                  n_features=2**20, alternate_sign=False, norm=None, dtype=np.float32)
    counts = vectorizer.transform(words(review) for review in reviews)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts[np.repeat(base_labeled, 5)])
    matrix = tfidf.transform(counts, copy=False)
    dates = np.array([r["timestamp"]/86400000. for r in reviews], dtype=np.float32)
    ratings = np.array([r["rating"] for r in reviews], dtype=np.float32)
    result = {}
    with np.load(REFERENCE) as cache:
        if not np.array_equal(cache["items"], items) or not np.array_equal(cache["gold"], gold):
            raise ValueError("Indexed scores do not align with the fixed validation split")
        for name, (known, anchor, _) in cases.items():
            pool, bounds, base, paired, old_indexed = (cache[f"{name}_{key}"] for key in
                                                      ("pool", "ends", "base", "paired", "known"))
            if not np.array_equal(known, old_indexed):
                raise ValueError("Indexed candidate membership differs from v30")
            choice, ends = subpool(pool, bounds, base, paired, anchor)
            pool, base, paired = pool[choice], base[choice], paired[choice]
            q = np.repeat(np.arange(len(gold)), np.diff(ends))
            if np.any(by_product[pool] < 0):
                raise ValueError("Every indexed candidate must have reference reviews")
            query_view, ref_view = (np.array(view) for view in VIEWS[name])
            x = phrase_pairs(matrix, dates, ratings, qrows[q], by_product[pool], query_view, ref_view)
            result.update({f"{name}_{key}": value for key, value in
                           zip(("pool", "ends", "base", "paired", "x"), (pool, ends, base, paired, x))})
            print(name, "scored indexed query/product pairs", len(pool), flush=True)
    return result


def ref_logits(values):
    probability = np.clip(values, 1e-5, 1-1e-5)
    return np.log(probability/(1-probability))


def fit_classifier(x, labels):
    return LGBMClassifier(n_estimators=120, learning_rate=.045, num_leaves=15, min_child_samples=75,
                          n_jobs=4, random_state=84, verbosity=-1, deterministic=True,
                          force_col_wise=True, reg_lambda=5).fit(x, labels)


def choose_swaps(anchor, pool, ends, base, paired, challenger, style):
    result = anchor.copy()
    established = (ref_logits(base)+ref_logits(paired))/2
    new = ref_logits(challenger)
    for q, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
        local = pool[lo:hi]
        current = local[:, None] == anchor[q, None, :]
        outside = np.flatnonzero(~current.any(1))
        inside = np.flatnonzero(current.any(1))
        if not len(inside) or not len(outside):
            continue
        before, after = established[lo:hi], new[lo:hi]
        guard = (before[inside] < ref_logits(np.float32(.20)))
        inside = inside[guard]
        if not len(inside):
            continue
        old, add = np.meshgrid(inside, outside)
        prior_gap = before[add]-before[old]
        evidence_gap = after[add]-after[old]
        if style == "confirmed":
            valid = (prior_gap > -.30) & (evidence_gap > 1.) & (challenger[lo+add] >= .025)
        else:
            valid = (prior_gap >= .15) & (evidence_gap >= .20) & (challenger[lo+add] >= .012)
        if valid.any():
            advantage = np.where(valid, .65*prior_gap+.35*evidence_gap, -np.inf)
            choice = np.unravel_index(advantage.argmax(), advantage.shape)
            rank = current[old[choice]].argmax()
            result[q, rank] = local[add[choice]]
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    items, gold, qids, cases = baseline()
    path = OUT / "features.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(qids, saved["qids"]):
                raise ValueError("The indexed-feature cache uses different query IDs")
            features = {key: saved[key] for key in saved.files if key != "qids"}
    else:
        features = prepare(items, gold, qids, cases)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, qids=qids, **features)
        path.with_suffix(".tmp").replace(path)
    features_elapsed = time.perf_counter()-started
    sections = list(GroupKFold(4).split(gold, groups=gold))
    joined = {}
    for name in cases:
        pool, ends, base, paired, x = (features[f"{name}_{key}"] for key in ("pool","ends","base","paired","x"))
        q = np.repeat(np.arange(len(gold)), np.diff(ends))
        joined[name] = (pool, ends, base, paired, x, q)
    probs = {name: np.empty(len(view[0]), np.float32) for name, view in joined.items()}
    fit_seconds, inference_seconds = 0., 0.
    for fold, (fit, held) in enumerate(sections, 1):
        fit_x, fit_y = [], []
        for pool, _, _, _, x, q in joined.values():
            retain = np.isin(q, fit)
            fit_x.append(x[retain])
            fit_y.append(pool[retain] == gold[q[retain]])
        started = time.perf_counter()
        model = fit_classifier(np.concatenate(fit_x), np.concatenate(fit_y))
        fit_seconds += time.perf_counter()-started
        started = time.perf_counter()
        for name, (_, _, _, _, x, q) in joined.items():
            keep = np.isin(q, held)
            probs[name][keep] = model.booster_.predict(x[keep])
        inference_seconds += time.perf_counter()-started
        print("Indexed phrase fold", fold, flush=True)
    records_out, logs = {"qids": qids}, []
    for name, (known, anchor, _) in cases.items():
        pool, ends, base, paired, _, q = joined[name]
        before = ranks_of(anchor, gold)
        available = np.bincount(q, (pool == gold[q]).astype(int), minlength=len(qids)) > 0
        records_out[f"{name}_before"] = before
        for style in ("confirmed","concordant"):
            revised = choose_swaps(anchor, pool, ends, base, paired, probs[name], style)
            assert np.array_equal(known[revised], known[anchor])
            rank = ranks_of(revised, gold)
            key = f"indexed_phrase_{style}"
            row = describe(key, rank, 10, before, name, "validation", "python indexed_phrase_residual.py",
                           candidate_hit=available | (before <= 10))
            row.update(swaps=int((anchor != revised).any(1).sum()), indexed_pool_hits=int(available.sum()),
                       feature_seconds=features_elapsed, train_seconds=fit_seconds,
                       inference_seconds=inference_seconds,
                       folds=[changes(rank[h], before[h])["delta_hits"] for _, h in sections])
            logs.append(row)
            records_out[f"{name}_{key}"] = rank
            print(name, style, row["r10"], "new/lost", row["new_hits"], row["lost_hits"],
                  "folds", row["folds"], flush=True)
    np.savez_compressed(OUT / "query_ranks.npz", **records_out)
    np.savez_compressed(OUT / "oof_scores.npz", qids=qids, **probs)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
