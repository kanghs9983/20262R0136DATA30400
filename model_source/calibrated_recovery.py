"""Validate calibrated candidate recovery with no references for the correct product."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from cold_ranking import normalized
from main import records, submit
from memory_expansion import DATA, OUT as MEMORY_OUT, V08, extract, fit_model, swap
from slot_allocation import OUT as JOINT_OUT, load_inputs, predict_rows, prepare
from v04_rival_fusion import rank_unseen, read_anchors


OUT = Path("outputs/v18_calibrated_recovery")
COLD_OUT = Path("outputs/v17_cold_ranking_passages")
V04 = Path("outputs/v04")
V15 = Path("submission/v15_memory_expansion/2024320335_final.csv")
V16 = Path("submission/v16_slot_allocation/2024320335_final.csv")
SUBMISSION = Path("submission/v18_calibrated_recovery/2024320335_final.csv")


def crossfit_scores(items, qids, ids, gold, fit, base, catalog_prior, *, reference_anchors=None):
    path = OUT / "cold_joint_scores.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(items, saved["items"]) or not np.array_equal(qids, saved["qids"]):
                raise ValueError("Misaligned recovery scores")
            return saved["scores"], saved["anchors"], saved["warm_memory"]
    original, rivals = load_inputs("valid", items, qids)
    with np.load(MEMORY_OUT / "validation_features.npz") as saved:
        pool, reference, ends, anchors, indexed = (
            saved[key] for key in ("pool", "x", "ends", "anchor", "known"))
    mixed = prepare(items, base, original, rivals, pool, reference, ends, anchors, indexed)
    del pool, reference, ends
    labels = items == gold[:, None]
    rows = records(DATA / "train_gold.json")
    by_product = {row["item_id"]: row for row in rows}
    by_query = {row["query_id"]: row for row in rows}
    catalog = records(DATA / "catalog.json")
    if not np.array_equal(ids, [row["item_id"] for row in catalog]):
        raise ValueError("Catalog order mismatch")
    queries = [by_query[qid] for qid in qids]
    fit_rows = [by_product[ids[i]] for i in fit]
    known = np.isin(np.arange(len(ids)), fit)
    v04 = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    initial = np.take_along_axis(items, np.lexsort((items,-v04), axis=1)[:, :10], axis=1)
    initial = rank_unseen(items, catalog_prior, initial, known)
    matches_reference = (np.array_equal(initial, reference_anchors) if reference_anchors is not None
                         else (initial == gold[:, None]).any(1).sum() == 2739)
    if not matches_reference:
        raise ValueError("Could not reproduce v09")
    cold_cache = OUT / "cold_reference_features.npz"
    if cold_cache.exists():
        with np.load(cold_cache) as saved:
            pool, reference, ends, anchors = (saved[key] for key in ("pool", "reference", "ends", "anchors"))
    else:
        pool, reference, ends, anchors, _ = extract(
            catalog, fit, fit, fit_rows, queries, items, base, initial, True)
        np.savez_compressed(cold_cache, pool=pool, reference=reference.astype(np.float32),
                            ends=ends, anchors=anchors)
    cold = prepare(items, base, original, rivals, pool, reference, ends, anchors, known)
    scores = np.empty(items.shape, dtype=np.float32)
    warm_memory = np.empty(len(pool), dtype=np.float32)
    row = np.repeat(np.arange(len(gold)), np.diff(ends))
    with np.load(MEMORY_OUT / "validation_features.npz") as saved:
        train_ref, train_ends, train_target = (saved[k] for k in ("x", "ends", "target"))
    train_row = np.repeat(np.arange(len(gold)), np.diff(train_ends))
    for fold, (train, test) in enumerate(GroupKFold(4).split(gold, groups=gold), start=1):
        model = fit_model(mixed[train].reshape(-1, mixed.shape[-1]), labels[train].ravel())
        scores[test] = predict_rows(model, cold[test])
        train_mask = np.isin(train_row, train)
        test_mask = np.isin(row, test)
        warm = fit_model(train_ref[train_mask], train_target[train_mask])
        warm_memory[test_mask] = warm.booster_.predict(reference[test_mask])
        print(f"Completed recovery fold {fold}/4", flush=True)
    v15 = swap(pool, ends, anchors, known, warm_memory, .025, compare_all=True)
    np.savez_compressed(path, scores=scores, anchors=v15, items=items, qids=qids, warm_memory=warm_memory)
    return scores, v15, warm_memory


def calibrate(items, probability, ordinal, eligible):
    """Transfer the within-query probability distribution to another model's ranking."""
    order = np.lexsort((items, -ordinal, ~eligible), axis=1)
    calibrated = np.sort(np.where(eligible, probability, -1.), axis=1)[:, ::-1]
    result = probability.copy()
    np.put_along_axis(result, order, calibrated, axis=1)
    return np.where(eligible, result, probability)


def replace(items, anchors, probability, known, cap, margin):
    """Promote supported unindexed products without adding indexed competitors."""
    out = anchors.copy()
    for i, (pool, row, scores) in enumerate(zip(items, anchors, probability, strict=True)):
        indices = {item: j for j, item in enumerate(pool)}
        incumbents = np.array([indices[item] for item in row])
        candidates = np.flatnonzero(~known[pool] & ~np.isin(pool, row))
        proposed = candidates[np.lexsort((pool[candidates], -scores[candidates]))][:cap]
        weakest = np.argsort(scores[incumbents], kind="stable")[:cap]
        for add, drop in zip(proposed, weakest):
            if scores[add] <= scores[incumbents[drop]] + margin:
                break
            out[i, drop] = pool[add]
    return out


def measure(items, gold, known, anchors, probability, ordinal):
    before = (anchors == gold[:, None]).any(1)
    eligible = ~known[items]
    adapted = calibrate(items, probability, ordinal, eligible)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    report = {"queries": len(gold), "baseline": int(before.sum()), "trials": {}}
    for strength in (0., .25, .5):
        combined = (1-strength)*probability + strength*adapted
        for cap in (1, 2, 4):
            for margin in (0., .004):
                output = replace(items, anchors, combined, known, cap, margin)
                hits = (output == gold[:, None]).any(1)
                report["trials"][f"{strength}/{cap}/{margin}"] = {
                    "hits": int(hits.sum()), "gained": int((hits & ~before).sum()),
                    "lost": int((before & ~hits).sum()),
                    "folds": [int(hits[t].sum()-before[t].sum()) for _,t in folds],
                    "cold_hits": int((hits & ~known[gold]).sum()),
                    "warm_hits": int((hits & known[gold]).sum()),
                }
    return report


def warm_strength(items, probability, known):
    return np.max(np.where(known[items], probability, 0.), axis=1)


def indexed_rate(reference, target, indexed):
    """Estimate the indexed fraction from validation rates at several score thresholds."""
    levels = np.array([.075, .1, .15, .2, .3])
    positive = (reference[indexed, None] >= levels).mean(0)
    negative = (reference[~indexed, None] >= levels).mean(0)
    observed = (target[:, None] >= levels).mean(0)
    informative = positive - negative > .05
    estimate = (observed[informative] - negative[informative]) / (positive - negative)[informative]
    if not len(estimate):
        raise ValueError("The validation scores cannot estimate the indexed-product rate")
    return float(np.clip(np.median(estimate), 0., 1.))


def recover(items, anchors, known, probability, catalog_prior, specialist, rate):
    eligible = ~known[items]
    ordinal = .65 * normalized(items, catalog_prior, eligible) + .35 * specialist
    score = .5 * probability + .5 * calibrate(items, probability, ordinal, eligible)
    result = replace(items, anchors, score, known, 4, 0.)
    # Require stronger independent review support when few queries match indexed products.
    minimum = float(np.interp(rate, [0., .35], [.06, .006]))
    for i, (pool, row) in enumerate(zip(items, result, strict=True)):
        selected = np.flatnonzero(np.isin(pool, row))
        available = np.flatnonzero(known[pool] & ~np.isin(pool, row))
        proposed = available[np.lexsort((pool[available], -score[i, available]))][:4]
        drop = selected[np.argsort(score[i, selected], kind="stable")[:4]]
        for new, old in zip(proposed, drop):
            if score[i, new] <= max(minimum, score[i, old]):
                break
            row[np.flatnonzero(row == pool[old])[0]] = pool[new]
    return result, minimum


def evaluate_adaptation(items, gold, known, anchors, probability, catalog_prior, specialist,
                        reference, reference_indexed, baseline, folds):
    warm = warm_strength(items, probability, known)
    out = np.empty_like(anchors)
    rates, thresholds = [], []
    for train, held in folds:
        rate = indexed_rate(reference[train], warm[held], reference_indexed[train])
        out[held], cutoff = recover(items[held], anchors[held], known, probability[held],
                                   catalog_prior[held], specialist[held], rate)
        rates.append(rate)
        thresholds.append(cutoff)
    before, after = [(row == gold[:, None]).any(1) for row in (baseline, out)]
    found = known[gold]
    return {
        "queries": len(gold), "baseline": int(before.sum()), "hits": int(after.sum()),
        "recall": float(after.mean()), "gained": int((after & ~before).sum()),
        "lost": int((before & ~after).sum()),
        "unindexed_before": int((before & ~found).sum()), "unindexed_after": int((after & ~found).sum()),
        "indexed_before": int((before & found).sum()), "indexed_after": int((after & found).sum()),
        "fold_deltas": [int(after[held].sum()-before[held].sum()) for _, held in folds],
        "estimated_indexed_rates": rates, "indexed_thresholds": thresholds,
    }


def predict(ids, reference, reference_indexed):
    with np.load(JOINT_OUT / "test_scores.npz") as saved:
        items, qids, probability = saved["items"], saved["qids"], saved["scores"]
    with np.load(COLD_OUT / "test_specialist_scores.npz") as saved:
        if not np.array_equal(items, saved["items"]) or not np.array_equal(qids, saved["qids"]):
            raise ValueError("The v16 and specialist scores use different test candidates")
        catalog_prior, specialist, known = (saved[k] for k in ("catalog_prior", "learned", "known"))
    prior = read_anchors(V15, qids, ids)
    v16 = read_anchors(V16, qids, ids)
    rate = indexed_rate(reference, warm_strength(items, probability, known), reference_indexed)
    out, threshold = recover(items, prior, known, probability, catalog_prior, specialist, rate)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[out])
    check(SUBMISSION, DATA)
    old = np.sort(v16, axis=1)
    delta = known[out].sum(1) - known[v16].sum(1)
    details = {"queries": len(items), "memberships_changed": int((np.sort(out, axis=1) != old).any(1).sum()),
               "more_indexed_slots": int((delta > 0).sum()), "fewer_indexed_slots": int((delta < 0).sum()),
               "estimated_indexed_rate": rate, "indexed_threshold": threshold}
    (OUT / "prediction_changes.json").write_text(json.dumps(details, indent=2), encoding="utf8")
    print(json.dumps(details), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-only", action="store_true")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids, qids = saved["item_ids"], saved["query_ids"]
    v04 = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rivals = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    with np.load(COLD_OUT / "oof_scores.npz") as saved:
        if not np.array_equal(items, saved["items"]) or not np.array_equal(gold, saved["gold"]):
            raise ValueError("Cold specialist scores have different inputs")
        catalog_prior, specialist = saved["base"], saved["mixed_signal"]
    with np.load(JOINT_OUT / "oof_anchor.npz") as saved:
        mixed_anchors, mixed_known, mixed_scores, mixed_v15 = (
            saved[key] for key in ("anchors", "known", "scores", "v15"))
    reference = warm_strength(items, mixed_scores, mixed_known)
    reference_indexed = mixed_known[gold]
    if args.predict:
        with (OUT / "adaptive_metrics.json").open(encoding="utf8") as stream:
            validation = json.load(stream)
        if min(result["recall"] for result in validation.values()) <= .7:
            raise ValueError("The prediction configuration has not passed both Recall@10 checks")
        predict(ids, reference, reference_indexed)
        return
    ordinal = .65 * normalized(items, catalog_prior, ~mixed_known[items]) + .35 * specialist
    mixed = measure(items, gold, mixed_known, mixed_anchors, mixed_scores, ordinal)
    (OUT / "mixed_metrics.json").write_text(json.dumps(mixed, indent=2), encoding="utf8")
    print("mixed:", sorted(mixed["trials"].items(), key=lambda pair: -pair[1]["hits"])[:3], flush=True)
    if args.mixed_only:
        return
    known = np.isin(np.arange(len(ids)), fit)
    scores, anchors, _ = crossfit_scores(items, qids, ids, gold, fit, .7*v04+.3*rivals, catalog_prior)
    if not (items[:, :, None] == anchors[:, None, :]).any(1).all():
        raise ValueError("Recovery anchor is outside the shared shortlist")
    ordinal = .65 * normalized(items, catalog_prior, ~known[items]) + .35 * specialist
    cold = measure(items, gold, known, anchors, scores, ordinal)
    (OUT / "cold_metrics.json").write_text(json.dumps(cold, indent=2), encoding="utf8")
    print("cold:", sorted(cold["trials"].items(), key=lambda pair: -pair[1]["hits"])[:5], flush=True)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    final = {
        "cold": evaluate_adaptation(items, gold, known, anchors, scores, catalog_prior, specialist,
                                    reference, reference_indexed, anchors, folds),
        "mixed": evaluate_adaptation(items, gold, mixed_known, mixed_v15, mixed_scores, catalog_prior, specialist,
                                     reference, reference_indexed, mixed_anchors, folds),
    }
    (OUT / "adaptive_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf8")
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
