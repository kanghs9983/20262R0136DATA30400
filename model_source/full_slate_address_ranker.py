"""Fit a new top-ten ranking over the union of legacy and address retrieval slates."""

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold

from boundary_posterior import align, validation_cases
from catalog_address_search import STRICT as V91
from competitive_query_ensemble import scatter
from expanded_candidate_union import append_errors
from independent_reference_cascade import OUT as V82
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v93_full_slate_address_ranker")
COMMAND = "cache/context-env/Scripts/python.exe -B full_slate_address_ranker.py"
V37 = Path("outputs/v37_semantic_contrast/local_vectors.npz")
SOURCE_FILES = (
    (V91 / "catalog_ranks.npz", "full_search"),
    (V91 / "catalog_ranks.npz", "address_descriptor"),
    (Path("outputs/v92_catalog_pretrained_addresses/catalog_ranks.npz"), "address_and_residual"),
    (Path("outputs/v88_supervised_title_reconstruction/predictions.npz"), "catalog_ranking"),
)


def extend(base, streams):
    output = []
    for q, row in enumerate(base):
        previous = row[row >= 0]
        admitted = [previous]
        for new in streams:
            candidates = new[q, ~np.isin(new[q], np.concatenate(admitted))]
            admitted.append(candidates[:14])
        output.append(np.concatenate(admitted))
    slate = np.full((len(output), max(map(len, output))), -1, np.int32)
    for q, items in enumerate(output):
        slate[q, :len(items)] = items
    return slate


def semantic_features(items, reviews, docs, titles):
    result = np.empty((*items.shape, 6), np.float32)
    for lo in range(0, len(items), 72):
        hi = min(lo+72, len(items))
        c = items[lo:hi].clip(min=0)
        r = reviews[lo:hi]
        outputs = []
        for vector in (titles, docs):
            d = vector[c]
            similarity = np.einsum("qrd,qkd->qkr", r, d, optimize=True)
            outputs.extend((similarity.max(2), similarity.mean(2), np.sort(similarity, axis=2)[..., -2:].mean(2)))
        result[lo:hi] = np.stack(outputs, axis=2)
    result[items < 0] = np.nan
    return result


def prepare(cases, streams, titles, docs, reviews, union):
    ready = {}
    rank_hint = np.broadcast_to(1/(12+np.arange(1, 301)), streams[0].shape)
    for name, (pool, matrix, reference, known) in cases.items():
        candidates = extend(pool, streams) if union else pool
        base = align(candidates, pool, matrix) if union else matrix
        known_indicator = ((candidates >= 0) & known[candidates.clip(min=0)]).astype(np.float32)
        new_features = np.stack([known_indicator, *[scatter(candidates, stream, rank_hint) for stream in streams]], axis=2)
        semantic = semantic_features(candidates, reviews, docs, titles)
        features = np.concatenate((base, new_features, semantic), axis=2, dtype=np.float32)
        ready[name] = candidates, features, reference
    return ready


def fit(cases, gold, train, held):
    features, outcomes, groups = [], [], []
    for ids, matrix, _ in cases.values():
        retained = ids[train]
        valid = (retained >= 0) & ~np.isin(retained, gold[held])
        target = retained == gold[train, None]
        use = (target & valid).any(1) & (valid.sum(1) > 1)
        mask = valid[use]
        features.append(matrix[train[use]][mask])
        outcomes.append(target[use][mask])
        groups.append(mask.sum(1))
    model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=11, n_estimators=260,
                       learning_rate=.040, num_leaves=29, min_child_samples=75, max_bin=127,
                       colsample_bytree=.88, reg_lambda=18, random_state=9307, n_jobs=6, verbosity=-1)
    return model.fit(np.concatenate(features), np.concatenate(outcomes).astype(np.int8), group=np.concatenate(groups)).booster_


def evaluate(cases, gold, qids, champion, challenger, label):
    scores = {name: np.zeros(item[0].shape, np.float32) for name, item in cases.items()}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    train_time, score_time = 0., 0.
    for i, (train, held) in enumerate(folds, 1):
        t = time.perf_counter()
        model = fit(cases, gold, train, held)
        train_time += time.perf_counter()-t
        t = time.perf_counter()
        for name, (pool, x, _) in cases.items():
            predicted = model.predict(x[held].reshape(-1, x.shape[-1]), num_threads=6).reshape(pool[held].shape)
            scores[name][held] = np.where(pool[held] >= 0, predicted, -np.inf)
        score_time += time.perf_counter()-t
        print("v93", label, "fold", i, "/", len(folds), flush=True)
    summary, comparisons, exports = [], [], {}
    for name, (pool, _, _) in cases.items():
        ordered = np.argsort(-scores[name], axis=1, kind="stable")
        ranked = np.take_along_axis(pool, ordered, axis=1)
        rank = ranks_of(ranked, gold)
        reference, previous = ranks_of(champion[name], gold), ranks_of(challenger[name], gold)
        key = "v93_"+label
        entry = describe(key, rank, ranked.shape[1], previous, name, "validation", COMMAND,
                         candidate_hit=(pool == gold[:, None]).any(1))
        entry.update(baseline_version="v82", candidate_union_oracle=float((pool == gold[:, None]).any(1).mean()),
                     train_seconds=train_time, inference_seconds=score_time, delta_hits_vs_v68=changes(rank, reference)["delta_hits"],
                     folds=[changes(rank[h], previous[h])["delta_hits"] for _, h in folds])
        summary.append(entry)
        comparisons.append((key, name, qids, previous, rank))
        exports[f"{name}_{label}"] = ranked
        exports[f"{name}_{label}_pool"] = pool
        exports[f"{name}_{label}_scores"] = scores[name]
        print(name, key, f"{entry['r10']:.5f}", "new/lost", entry["new_hits"], entry["lost_hits"],
              "oracle", f"{entry['candidate_union_oracle']:.5f}", flush=True)
    return summary, comparisons, exports


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    cases = validation_cases(gold, qids, data)
    with np.load(V37) as local, np.load(V68 / "predictions.npz") as v68, np.load(V82 / "predictions.npz") as v82:
        if not all(np.array_equal(z["qids"], qids) for z in (local, v68, v82)):
            raise ValueError("Catalog ranking sources differ in validation order")
        review, titles, docs = (local[k] for k in ("reviews", "titles", "documents"))
        champion = {k: v68[f"{k}_v68_reference_only_pool"] for k in cases}
        challenger = {k: v82[f"{k}_v82_combined"] for k in cases}
    streams = []
    for path, key in SOURCE_FILES:
        with np.load(path) as z:
            if not np.array_equal(z["qids"], qids):
                raise ValueError("A neural retrieval source uses a different set of held queries")
            streams.append(z[key])
    logs, errors, output = [], [], {"qids": qids}
    for name, use_union in (("existing_slate", False), ("expanded_slate", True)):
        trial = prepare(cases, streams, titles, docs, review, use_union)
        rows, changes_by_query, predictions = evaluate(trial, gold, qids, champion, challenger, name)
        logs.extend(rows)
        errors.extend(changes_by_query)
        output.update(predictions)
        del trial
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **output)
    append_errors(errors)
    update_experiments(logs)


if __name__ == "__main__":
    main()
