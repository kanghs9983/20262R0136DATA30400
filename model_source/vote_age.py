"""Compare helpful votes after adjusting for the review's posting period."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from catalog_history import v22_cases
from history_refinement import REVIEW_MARGIN
from main import records
from memory_expansion import fit_model, swap
from metadata_allocation import DATA, OUT as V22, V04
from review_metadata_ranker import JOINT_OUT, metadata
from review_pair_history import OUT as V23_PAIRS
from review_pair_history import embeddings, encoder, features, validation_views


OUT = Path("outputs/v24_vote_age")
VOTE_FEATURES = 8
PERIOD = 180


def vote_profile(review_metadata):
    reviews = review_metadata.reshape(-1, 4)
    origin = int(reviews[:, 0].min())
    bins = int((reviews[:, 0].max() - origin) / PERIOD) + 1

    def group(values):
        time = ((values[..., 0] - origin) // PERIOD).astype(np.int32).clip(0, bins-1)
        star = values[..., 1].astype(np.int32).clip(1, 5) - 1
        return time, 2*star + values[..., 3].astype(np.int32)

    time, rating_verified = group(reviews)
    index = 10*time + rating_verified
    votes = reviews[:, 2]

    def smooth(weight=None):
        counts = np.bincount(index, weights=weight, minlength=bins*10).reshape(bins, 10).astype(float)
        return gaussian_filter1d(counts, 1.25, axis=0)

    count = smooth()

    def expectation(weight):
        total = smooth(weight)
        overall = total.sum(1, keepdims=True) / count.sum(1, keepdims=True).clip(min=1e-8)
        return (total + 35*overall) / (count + 35)

    mean = expectation(votes)
    scale = np.sqrt((expectation(votes**2) - mean**2).clip(min=.08))
    probability = expectation(votes > 0)

    def residuals(values):
        at = group(values)
        helpful = values[..., 2]
        return (helpful - mean[at]) / scale[at], (helpful > 0) - probability[at]

    return residuals


def vote_features(profile, query, reference, row, index):
    query_value, query_any = profile(query)
    ref_value, ref_any = profile(reference)
    result = np.empty((len(row), VOTE_FEATURES), dtype=np.float32)
    for first in range(0, len(row), 16_384):
        batch = slice(first, first+16_384)
        q, r = row[batch], index[batch]
        a, b = query_value[q], ref_value[r]
        distance = np.abs(a[:, :, None] - b[:, None, :])
        gap = np.abs(query[q, :, None, 0] - reference[r, None, :, 0])
        nearest = np.take_along_axis(distance, gap.argmin(2, keepdims=True), axis=2)
        result[batch] = np.column_stack((
            a.mean(1), b.mean(1), np.abs(a.mean(1)-b.mean(1)),
            np.abs(a.std(1)-b.std(1)), distance.mean((1, 2)), nearest.mean((1, 2)),
            np.abs(query_any[q].mean(1)-ref_any[r].mean(1)),
            np.abs(a.max(1)-b.max(1)),
        ))
    return result


def evaluate(items, gold, views):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    with np.load(V22 / "oof_catalog_timeline.npz") as saved:
        cases = v22_cases(items, gold, saved["scores"])
    row = {name: np.repeat(np.arange(len(gold)), np.diff(ends)) for name, (_, ends, _, _) in views.items()}
    pool, _, train_x, _ = views["main"]
    target = pool == gold[row["main"]]
    predictions = {name: np.empty((2, len(view[0])), dtype=np.float32) for name, view in views.items()}
    for fold, (train, held) in enumerate(folds, 1):
        learn = np.isin(row["main"], train)
        for i, columns in enumerate((slice(None, -VOTE_FEATURES), slice(None))):
            model = fit_model(train_x[learn, columns], target[learn])
            for name, (_, _, x, _) in views.items():
                take = np.isin(row[name], held)
                predictions[name][i, take] = model.booster_.predict(x[take, columns])
        print(f"Vote adjustment fold {fold}/4", flush=True)
    report = {}
    for name, (pool, ends, _, _) in views.items():
        known, initial = cases[name]
        old, new = predictions[name]
        anchor = swap(pool, ends, initial, known, old, REVIEW_MARGIN, compare_all=True)
        before = (anchor == gold[:, None]).any(1)
        trials = {}
        for mode, weight, margin in [("replace", w, REVIEW_MARGIN) for w in (.3, .6, 1.)] + [
            ("extra", w, m) for w in (0., .6, 1.) for m in (.015, .025, .04)
        ]:
            base = initial if mode == "replace" else anchor
            score = (1-weight)*old + weight*new
            ranked = swap(pool, ends, base, known, score, margin, compare_all=True)
            hit = (ranked == gold[:, None]).any(1)
            trials[f"{mode}/{weight}/{margin}"] = {"delta": int(hit.sum()-before.sum()),
                "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
        report[name] = {"v23_indexed_hits": int((before & known[gold]).sum()), "trials": trials}
        print(name, sorted(trials.items(), key=lambda p: (-p[1]["delta"], p[1]["lost"]))[:4], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def score_test(train, gold, indexed, e, meta, model_parts, extra):
    pool, ends, x, _ = train
    model = fit_model(x, pool == np.repeat(gold, np.diff(ends)))
    with np.load(V23_PAIRS / "test_scores.npz") as old:
        items, qids, pool, ends, known = (old[k] for k in ("items", "qids", "pool", "ends", "known"))
    with np.load(JOINT_OUT / "test_review_evidence.npz") as saved:
        for key, expected in (("pool", pool), ("ends", ends), ("items", items), ("qids", qids)):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"Test review evidence does not match v23 {key}")
        memory = saved["memory"]
    queries = records(DATA / "test_queries.json")
    if qids.tolist() != [r["query_id"] for r in queries] or not np.array_equal(np.sort(indexed), np.flatnonzero(known)):
        raise ValueError("Review inputs do not match v23")
    query, query_meta = embeddings(queries, *model_parts), metadata(queries)
    ref, ref_meta = e[indexed], meta[indexed]
    score = np.zeros(len(pool), dtype=np.float32)
    for offset in range(5):
        q, r = (offset+np.arange(2)) % 5, (offset+np.arange(3)) % 5
        ref_view, ref_dates = ref[:, r], ref_meta[:, r]
        for start in range(0, len(items), 768):
            stop = min(start+768, len(items))
            span = slice(ends[start], ends[stop])
            batch = features(query[start:stop][:, q], ref_view, query_meta[start:stop][:, q], ref_dates,
                             indexed, pool[span], ends[start:stop+1]-ends[start], memory[span], len(e), extra)
            score[span] += model.booster_.predict(batch) / 5
        print("Adjusted vote view", offset+1, flush=True)
    np.savez_compressed(OUT / "test_scores.npz", items=items, qids=qids, pool=pool, ends=ends,
                        known=known, scores=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--fit-references", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    labeled = records(DATA / "train_gold.json")
    lookup = {item: i for i, item in enumerate(ids)}
    indexed = np.array([lookup[row["item_id"]] for row in labeled])
    model_parts = encoder(fit)
    e = np.zeros((len(ids), 5, 96), dtype=np.float32)
    meta = np.zeros((len(ids), 5, 4), dtype=np.float32)
    e[indexed], meta[indexed] = embeddings(labeled, *model_parts), metadata(labeled)
    profile = vote_profile(meta[fit])

    def extra(query, ref, row, index):
        return vote_features(profile, query, ref, row, index)

    views = {name: rest for name, *rest in validation_views(items, gold, fit, e, meta, len(ids), extra)}
    if args.export_test:
        score_test(views["main"], gold, fit if args.fit_references else indexed, e, meta, model_parts, extra)
    else:
        evaluate(items, gold, views)


if __name__ == "__main__":
    main()
