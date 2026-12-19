"""Fit independent indexed relevance and ranking heads for multi-slot recovery."""

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.model_selection import GroupKFold

from competitive_query_ensemble import normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from indexed_phrase_residual import OUT as V32, ref_logits
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v71_indexed_coverage")
V22 = Path("outputs/v22_metadata_allocation")
MEMORY = {"main": Path("outputs/v15_memory_expansion/validation_features.npz"),
          "alternate": Path("outputs/v21_review_metadata/alternate_review_features.npz")}
COMMAND = "python -B indexed_coverage_reranker.py"
POLICIES = {"two_slots": (2, 5, .012), "three_slots": (3, 3, .006)}


def flat_to_dense(pool, ends, width=None):
    if width is None:
        width = int(np.diff(ends).max())
    shape = (len(ends)-1, width)
    items = np.full(shape, -1, np.int32)
    q = np.repeat(np.arange(shape[0]), np.diff(ends))
    cols = np.arange(len(pool))-ends[q]
    items[q, cols] = pool
    return items, q, cols


def feature_set(candidates, ends, memory, phrase_pool, phrase_ends, phrase):
    items, q, cols = flat_to_dense(candidates, ends)
    phrase_items, pq, pc = flat_to_dense(phrase_pool, phrase_ends)
    lookup = np.full(phrase_items.shape, -1, np.int32)
    lookup[pq, pc] = np.arange(len(phrase_pool))
    indices = scatter(items, phrase_items, lookup, -1).astype(np.int32)[q, cols]
    raw = np.full((len(candidates), phrase.shape[1]), np.nan, np.float32)
    available = indices >= 0
    raw[available] = phrase[indices[available]]
    # Keep continuous retrieval and reference evidence. Slot membership is added after fitting.
    memory = memory[:, :12].astype(np.float32)
    dense = np.concatenate((memory, raw, np.log1p(np.maximum(raw[:, :7], 0.))), axis=1)
    x = np.full((*items.shape, dense.shape[1]), np.nan, np.float32)
    x[q, cols] = dense
    return items, x


def fit_rankers(items, x, gold, fit, excluded):
    target = items[fit] == gold[fit, None]
    eligible = (items[fit] >= 0) & ~np.isin(items[fit], excluded)
    good = (target & eligible).any(1) & (eligible.sum(1) > 1)
    eligible, target = eligible[good], target[good]
    features = x[fit[good]][eligible]
    labels = target[eligible]
    settings = dict(n_estimators=200, learning_rate=.038, num_leaves=19, min_child_samples=50,
                    colsample_bytree=.85, reg_lambda=12, random_state=7104, verbosity=-1, n_jobs=6)
    binary = LGBMClassifier(**settings).fit(features, labels)
    ranker = LGBMRanker(**settings, objective="lambdarank", lambdarank_truncation_level=12).fit(
        features, labels.astype(np.int8), group=eligible.sum(1))
    return binary.booster_, ranker.booster_


def predict(models, x, items):
    values = []
    for model, temperature in zip(models, (1., 1.1), strict=True):
        logits = model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=6).reshape(items.shape)
        values.append(ranked_probability(np.where(items >= 0, logits, -np.inf), temperature))
    return values


def phrase_probability(items, ids, ends, base, pair, trained):
    refs, row, cols = flat_to_dense(ids, ends)
    legacy = np.full(refs.shape, -np.inf)
    language = np.zeros(refs.shape)
    legacy[row, cols] = (ref_logits(base)+ref_logits(pair))/2
    language[row, cols] = trained
    return scatter(items, refs, normalize(language)), scatter(items, refs, ranked_probability(legacy, .95))


def revise(anchor, items, known, probabilities, conditional_mass, method):
    cap, protected, margin = POLICIES[method]
    binary, ranker, phrase, reference = probabilities
    learned = .55*binary+.45*ranker
    prior = .5*(phrase+reference)
    posterior = (.72*learned+.28*prior)*conditional_mass
    result = anchor.copy()
    for q, row in enumerate(items):
        member = row[:, None] == anchor[q]
        new = np.flatnonzero((row >= 0) & ~member.any(1))
        old = np.flatnonzero(member[:, protected:].any(1))
        add = new[np.argsort(-posterior[q, new], kind="stable")[:cap]]
        drop = old[np.argsort(posterior[q, old], kind="stable")[:cap]]
        for a, b in zip(add, drop):
            gain = posterior[q, a]-posterior[q, b]
            if gain <= margin or posterior[q, a] < .014:
                break
            if min(binary[q, a]-binary[q, b], ranker[q, a]-ranker[q, b]) < -.008:
                continue
            if known[row[a]] and known[row[b]]:
                result[q, member[b].argmax()] = row[a]
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    cases = {}
    with np.load(V68 / "predictions.npz") as baseline, np.load(V32 / "features.npz") as refs, \
         np.load(V32 / "oof_scores.npz") as phrase, np.load(V22 / "oof_scores.npz") as meta:
        original = data["original"]
        if (not all(np.array_equal(f["qids"], qids) for f in (baseline, refs, phrase))
                or not np.array_equal(meta["items"], original) or not np.array_equal(meta["gold"], gold)):
            raise ValueError("Indexed coverage archives differ from the fixed validation split")
        for name in PARTITIONS:
            known = data[f"{name}_known"]
            p, e, x, b, t = (refs[f"{name}_{k}"] for k in ("pool", "ends", "x", "base", "paired"))
            with np.load(MEMORY[name]) as saved:
                pool, ends, mem = (saved[k] for k in ("pool", "ends", "x"))
            if not np.array_equal(meta[f"{name}_pool"], pool) or not np.array_equal(meta[f"{name}_ends"], ends):
                raise ValueError("Reference memory differs from the fixed candidate list")
            items, features = feature_set(pool, ends, mem, p, e, x)
            if not known[pool].all():
                raise ValueError("An indexed training candidate lacks a reference")
            score = phrase_probability(items, p, e, b, t, phrase[name])
            mass = (normalize(meta[f"{name}_joint"])*known[original]).sum(1, keepdims=True)
            cases[name] = (items, features, score, mass, known, baseline[f"{name}_v68_reference_only_pool"])

    width = max(case[0].shape[1] for case in cases.values())
    fit_items = np.concatenate([np.pad(v[0], ((0, 0), (0, width-v[0].shape[1])), constant_values=-1)
                                for v in cases.values()])
    fit_x = np.concatenate([np.pad(v[1], ((0, 0), (0, width-v[1].shape[1]), (0, 0)), constant_values=np.nan)
                            for v in cases.values()])
    folds = list(GroupKFold(4).split(gold, groups=gold))
    learned = {name: np.zeros((2, *case[0].shape), np.float32) for name, case in cases.items()}
    train_seconds = 0.
    for fold, (fit, held) in enumerate(folds, 1):
        start = time.perf_counter()
        models = fit_rankers(fit_items, fit_x, np.tile(gold, len(cases)), np.r_[fit, fit+len(gold)], gold[held])
        train_seconds += time.perf_counter()-start
        for name, (items, x, *_) in cases.items():
            learned[name][:, held] = predict(models, x[held], items[held])
        print("v71 product fold", fold, "/", len(folds), flush=True)
    logs, comparisons, saved = [], [], {"qids": qids}
    for name, (items, _, phrase, mass, known, anchor) in cases.items():
        before = ranks_of(anchor, gold)
        coverage = (before <= 10) | (items == gold[:, None]).any(1)
        saved[f"{name}_items"] = items
        saved[f"{name}_learned"] = learned[name]
        for method, (cap, protected, _) in POLICIES.items():
            start = time.perf_counter()
            result = revise(anchor, items, known, (*learned[name], *phrase), mass, method)
            if (not np.array_equal(result[:, :protected], anchor[:, :protected])
                    or not np.array_equal(known[result], known[anchor]) or (result != anchor).sum(1).max() > cap):
                raise ValueError("Indexed coverage violated its slot policy")
            rank = ranks_of(result, gold)
            key = "v71_"+method
            entry = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=coverage)
            entry.update(baseline_version="v68", candidate_union_oracle=float(coverage.mean()),
                         swaps=int((result != anchor).sum()), train_seconds=train_seconds,
                         inference_seconds=time.perf_counter()-start,
                         folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
            logs.append(entry)
            comparisons.append((key, name, qids, before, rank))
            saved[f"{name}_{key}"] = result
            print(name, method, f"{entry['r10']:.5f}", "new/lost", entry["new_hits"], entry["lost_hits"],
                  "folds", entry["folds"], "swaps", entry["swaps"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **saved)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


if __name__ == "__main__":
    main()
