"""Train equal-text verification for new address candidates and existing finalists."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from address_posterior_portfolio import OUT as V95
from attribute_ranker import pair_features, review_evidence
from boundary_posterior import OUT as V72
from competitive_query_ensemble import scatter
from evidence_cross_encoder import pack_catalog, pack_reviews, score_pairs
from expanded_candidate_union import append_errors
from full_slate_address_ranker import V37, semantic_features
from independent_evidence_consensus import OUT as V89
from independent_reference_cascade import OUT as V82
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import validation
from retrieval_audit import changes, describe, ranks_of, update_experiments
from retrieval_ranker import catalog_attributes
from shared_slate_recovery import model_and_tokenizer

OUT = Path("outputs/v98_address_candidate_verifier")
COMMAND = "cache/context-env/Scripts/python.exe -B address_candidate_verifier.py"
SOURCES = (
    (Path("outputs/v91_strict_catalog_address_search/catalog_ranks.npz"), "full_search"),
    (Path("outputs/v91_strict_catalog_address_search/catalog_ranks.npz"), "address_descriptor"),
    (Path("outputs/v92_catalog_pretrained_addresses/catalog_ranks.npz"), "address_and_residual"),
    (Path("outputs/v94_multireview_catalog_addresses/catalog_ranks.npz"), "review_mixture"),
)
POLICIES = ("calibrated_set", "cross_confirmed")


def nominees(streams, old_pool, anchor, previous):
    rows = []
    for q, prior in enumerate(anchor):
        ranked = np.concatenate([source[q, :180] for source in streams])
        candidates, mapping = np.unique(ranked, return_inverse=True)
        weights = np.tile(1/(15+np.arange(1, 181)), len(streams))
        strength = np.bincount(mapping, weights=weights)
        novel = ~np.isin(candidates, old_pool[q])
        order = np.lexsort((candidates, -strength))
        external = candidates[order[novel[order]][:16]]
        prior_set = previous[q, :24]
        mature = prior_set[(prior_set >= 0) & np.isin(prior_set, old_pool[q]) & ~np.isin(prior_set, prior)][:9]
        rows.append(np.r_[prior[5:], mature, external])
    items = np.full((len(anchor), max(map(len, rows))), -1, np.int32)
    for q, ids in enumerate(rows):
        items[q, :len(ids)] = ids
    return items


def deduplicate(slates):
    all_items = []
    for rows in zip(*slates, strict=True):
        complete = np.concatenate(rows)
        all_items.append(np.unique(complete[complete >= 0]))
    combined = np.full((len(all_items), max(map(len, all_items))), -1, np.int32)
    for q, row in enumerate(all_items):
        combined[q, :len(row)] = row
    return combined


def score_text(qids, pairs, catalog, reviews):
    path = OUT / "frozen_text.npz"
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(z["qids"], qids) or not np.array_equal(z["items"], pairs):
                raise ValueError("Address text cache uses another slate")
            return z["scores"], float(z["seconds"]), float(z["gpu_mib"])
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    tokenizer, model = model_and_tokenizer(device)
    packed_title, packed_body, idf = pack_catalog(tokenizer, catalog)
    packed_review = pack_reviews(tokenizer, reviews)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    use = pairs >= 0
    print("Direct address slate text verification", int(use.sum()), "held query-product pairs", flush=True)
    raw = score_pairs(model, tokenizer, packed_review, packed_title, packed_body, idf, pairs, use, device)
    elapsed = time.perf_counter()-start
    memory = torch.cuda.max_memory_allocated()/2**20
    np.savez_compressed(path, qids=qids, items=pairs, scores=raw, seconds=elapsed, gpu_mib=memory)
    return raw, elapsed, memory


def attributes(items, products, lexical, idf, size):
    result = np.full((*items.shape, 17), np.nan, np.float32)
    for q, row in enumerate(items):
        mask = row >= 0
        result[q, mask] = [pair_features(lexical[q], products[p], idf, size[p]) for p in row[mask]]
    return result


def build_features(items, anchor, known, old, sources, cross, semantics, lexical):
    valid = items >= 0
    belongs = items[..., None] == anchor[:, None, :]
    position = np.where(belongs.any(2), belongs.argmax(2)+1, 11)
    novel = (scatter(items, old, np.ones(old.shape)) == 0) & valid
    best = np.where(valid, cross, -np.inf).max(1, keepdims=True)
    centered = cross-best
    scores = [scatter(items, source, np.broadcast_to(1/(12+np.arange(1, 301)), source.shape)) for source in sources]
    context = np.stack((np.log1p(position), belongs.any(2), novel, valid & known[items.clip(min=0)],
                        cross, centered, *scores), axis=2)
    return np.concatenate((context, semantics, lexical), axis=2, dtype=np.float32), novel


def train(cases, gold, fit, held):
    features, labels, weights = [], [], []
    for items, x, _, _ in cases.values():
        ids = items[fit]
        eligible = (ids >= 0) & ~np.isin(ids, gold[held])
        y = ids == gold[fit, None]
        features.append(x[fit][eligible])
        labels.append(y[eligible])
        weight = np.broadcast_to(26/eligible.sum(1, keepdims=True).clip(min=1), eligible.shape)
        weights.append(weight[eligible])
    model = LGBMClassifier(n_estimators=210, learning_rate=.037, num_leaves=19, max_bin=127,
                           colsample_bytree=.88, reg_lambda=16, min_child_samples=55,
                           random_state=9801, n_jobs=6, verbosity=-1)
    return model.fit(np.concatenate(features), np.concatenate(labels), sample_weight=np.concatenate(weights)).booster_


def choose(anchor, pool, p, cross, policy):
    result = anchor.copy()
    for q, row in enumerate(pool):
        present = row[:, None] == anchor[q]
        outside = np.flatnonzero((row >= 0) & ~present.any(1))
        inside = np.flatnonzero(present[:, 5:].any(1))
        for _ in range(2 if policy == "calibrated_set" else 1):
            if not len(outside) or not len(inside):
                break
            a, b = np.meshgrid(outside, inside)
            confidence = p[q, a]-p[q, b]
            allowed = (confidence >= .013) & (p[q, a] >= .027)
            if policy == "cross_confirmed":
                allowed &= cross[q, a]-cross[q, b] >= .35
            if not allowed.any():
                break
            found = np.unravel_index(np.where(allowed, confidence, -np.inf).argmax(), allowed.shape)
            add, drop = a[found], b[found]
            result[q, present[drop].argmax()] = row[add]
            outside, inside = outside[outside != add], inside[inside != drop]
    if not np.array_equal(anchor[:, :5], result[:, :5]):
        raise ValueError("Re-ranking removed a protected incumbent")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    catalog, _, _, reviews, ordered = validation()
    if not np.array_equal(ordered, qids):
        raise ValueError("Address verifier uses a different held product split")
    sources = []
    for path, name in SOURCES:
        with np.load(path) as z:
            if not np.array_equal(z["qids"], qids):
                raise ValueError("An address stream uses another query order")
            sources.append(z[name])
    cases, starts, old_pools, anchors = {}, {}, {}, {}
    with np.load(V72 / "predictions.npz") as old, np.load(V95 / "predictions.npz") as wide, \
         np.load(V82 / "predictions.npz") as incumbent, np.load(V89 / "predictions.npz") as ref:
        if not all(np.array_equal(z["qids"], qids) for z in (old, wide, incumbent, ref)):
            raise ValueError("Existing candidates are not aligned to address search")
        for name in PARTITIONS:
            a = incumbent[f"{name}_v82_combined"]
            old_pools[name] = old[f"{name}_pool"]
            previous = wide[f"{name}_v95_two_rankers"]
            starts[name] = nominees(sources, old_pools[name], a, previous)
            anchors[name] = a, ranks_of(previous, gold), ranks_of(ref[f"{name}_v89_agreement"], gold)
    slate = deduplicate(starts.values())
    direct, seconds, gpu = score_text(qids, slate, catalog, reviews)
    prods, idf, size = catalog_attributes(catalog)
    text = [review_evidence(r) for r in reviews]
    with np.load(V37) as z:
        if not np.array_equal(z["qids"], qids):
            raise ValueError("Catalog semantic vectors are from different held queries")
        packed, docs, titles = (z[k] for k in ("reviews", "documents", "titles"))
    for name, items in starts.items():
        cross = scatter(items, slate, direct)
        semantic = semantic_features(items, packed, docs, titles)
        attr = attributes(items, prods, text, idf, size)
        matrix, novel = build_features(items, anchors[name][0], data[f"{name}_known"], old_pools[name], sources, cross, semantic, attr)
        cases[name] = items, matrix, cross, novel

    folds = list(GroupKFold(4).split(gold, groups=gold))
    posterior = {k: np.zeros(case[0].shape, np.float32) for k, case in cases.items()}
    start = time.perf_counter()
    for i, (fit, held) in enumerate(folds, 1):
        model = train(cases, gold, fit, held)
        for name, (items, x, *_) in cases.items():
            probability = model.predict(x[held].reshape(-1, x.shape[-1]), num_threads=6).reshape(items[held].shape)
            posterior[name][held] = np.where(items[held] >= 0, probability, 0.)
        print("v98 held fold", i, "/ 4", flush=True)
    train_seconds = time.perf_counter()-start

    logs, errors, payload = [], [], {"qids": qids}
    for name, (items, _, cross, novel) in cases.items():
        base, v95, v89 = anchors[name]
        before = ranks_of(base, gold)
        offered = (items == gold[:, None])
        covered = (before <= 10) | offered.any(1)
        payload[f"{name}_items"] = items
        payload[f"{name}_probabilities"] = posterior[name]
        for policy in POLICIES:
            result = choose(base, items, posterior[name], cross, policy)
            rank = ranks_of(result, gold)
            key = "v98_"+policy
            row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=covered)
            row.update(baseline_version="v82", candidate_union_oracle=float(covered.mean()),
                       offered_new_address_targets=int(((offered & novel).any(1) & (before > 10)).sum()),
                       new_from_address_slate=int(((rank <= 10) & (before > 10) & (offered & novel).any(1)).sum()),
                       delta_hits_vs_v95=changes(rank, v95)["delta_hits"], delta_hits_vs_v89=changes(rank, v89)["delta_hits"],
                       folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                       train_seconds=train_seconds, inference_seconds=seconds, gpu_peak_allocated_mib=gpu,
                       swaps=int((base != result).sum()))
            logs.append(row)
            errors.append((key, name, qids, before, rank))
            payload[f"{name}_{key}"] = result
            print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                  "address offered/hit", row["offered_new_address_targets"], row["new_from_address_slate"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **payload)
    append_errors(errors)
    update_experiments(logs)


if __name__ == "__main__":
    main()
