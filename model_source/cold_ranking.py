"""Specialize candidate ranking for products without labeled reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRanker
from scipy.special import logit
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from main import records, submit
from memory_expansion import DATA, V08, fit_model
from slot_allocation import OUT as JOINT_OUT, load_inputs, ordered_positions
from v04_rival_fusion import load_test_scores, rank_unseen, read_anchors
from v08_variant_fusion import adjust


OUT = Path("outputs/v17_cold_ranking")
V04 = Path("outputs/v04")
ANCHOR = Path("submission/v16_slot_allocation/2024320335_final.csv")
SUBMISSION = Path("submission/v17_cold_ranking/2024320335_final.csv")
EXTRA = (("v05", "retrieval"), ("v06", "terms"), ("v07", "category"))


def read_features(stage, items, qids, span_path=None):
    original, rival = load_inputs(stage, items, qids)
    extra = []
    paths = [Path("outputs") / version / f"{stage}_{name}.npz" for version, name in EXTRA]
    if span_path is not None:
        paths.append(span_path)
    for path in paths:
        with np.load(path) as f:
            if not np.array_equal(f["items"], items.ravel()) or not np.array_equal(f["query_ids"], qids):
                raise ValueError(f"{path} has a different candidate order")
            extra.append(f["features"].reshape(*items.shape, -1))
    return original, rival, extra


def features(original, rival, extra, eligible):
    raw = np.concatenate((original, rival, *extra), axis=2, dtype=np.float32)
    comparison = raw[:, :, 21:]
    valid = np.isfinite(comparison) & eligible[:, :, None]
    n = valid.sum(axis=1, keepdims=True).clip(min=1)
    mean = np.where(valid, comparison, 0.).sum(axis=1, keepdims=True) / n
    difference = np.where(valid, comparison - mean, 0.)
    scale = np.maximum(np.sqrt((difference ** 2).sum(axis=1, keepdims=True) / n), 1e-5)
    relative = np.where(valid, difference / scale, np.nan).astype(np.float32)
    return np.concatenate((raw, relative), axis=2)


def fit_specialists(x, target, eligible):
    keep = (target & eligible).any(1)
    eligible = eligible[keep]
    train = x[keep][eligible]
    labels = target[keep][eligible]
    ranker = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=12,
        n_estimators=240, learning_rate=.035, num_leaves=23, min_child_samples=65,
        reg_lambda=8, colsample_bytree=.8, random_state=941, verbosity=-1, n_jobs=5)
    ranker.fit(train, labels.astype(np.int8), group=eligible.sum(axis=1))
    classifier = fit_model(train, labels)
    return ranker, classifier


def model_scores(models, x):
    flat = x.reshape(-1, x.shape[-1])
    ranker, classifier = models
    a = ranker.booster_.predict(flat).reshape(x.shape[:2])
    b = classifier.booster_.predict(flat, raw_score=True).reshape(x.shape[:2])
    return a, b


def normalized(items, values, eligible):
    order = ordered_positions(items, np.where(eligible, values, -np.inf))
    ranked = np.take_along_axis(values, order, axis=1)
    n = eligible.sum(1, keepdims=True).clip(min=1)
    upper = ranked[:, :1]
    lower = np.take_along_axis(ranked, np.minimum(n - 1, 24), axis=1)
    return ((values - upper) / np.maximum(upper - lower, .05)).clip(-4., 0.)


def refine(items, anchors, base, learned, known, strength, cap):
    eligible = ~known[items]
    scores = (1-strength) * normalized(items, base, eligible) + strength * learned
    out = anchors.copy()
    for i, row in enumerate(anchors):
        candidates = items[i]
        replaceable = np.flatnonzero(~known[row])
        if not len(replaceable):
            continue
        selected = np.flatnonzero(np.isin(candidates, row[replaceable]))
        outside = np.flatnonzero(eligible[i] & ~np.isin(candidates, row))
        additions = outside[np.lexsort((candidates[outside], -scores[i, outside]))][:cap]
        removals = selected[np.lexsort((candidates[selected], scores[i, selected]))][:cap]
        for new, old in zip(additions, removals):
            if scores[i, new] <= scores[i, old] + .01:
                break
            out[i, np.flatnonzero(row == candidates[old])[0]] = candidates[new]
    if not np.array_equal(out[known[anchors]], anchors[known[anchors]]):
        raise ValueError("An indexed-product slot changed")
    return out


def validate(items, gold, known, x, adjusted, anchor, mixed_x, mixed_known):
    eligible = ~known[items]
    truth = items == gold[:, None]
    folds = list(GroupKFold(4).split(gold, groups=gold))
    a, b = (np.empty(items.shape, dtype=np.float32) for _ in range(2))
    mixed_a, mixed_b = (np.empty(items.shape, dtype=np.float32) for _ in range(2))
    for fold, (train, test) in enumerate(folds, start=1):
        models = fit_specialists(x[train], truth[train], eligible[train])
        a[test], b[test] = model_scores(models, x[test])
        mixed_a[test], mixed_b[test] = model_scores(models, mixed_x[test])
        print(f"Finished cold fold {fold}/4", flush=True)
    mixed = .5 * (normalized(items, a, eligible) + normalized(items, b, eligible))
    mixed_eligible = ~mixed_known[items]
    mixed_signal = .5 * (normalized(items, mixed_a, mixed_eligible) + normalized(items, mixed_b, mixed_eligible))
    before = (anchor == gold[:, None]).any(1)
    report = {"queries": len(gold), "v09_hits": int(before.sum()), "trials": {}}
    assert before.sum() == 2739
    for strength in (.25, .5, .75, 1.):
        for cap in (1, 3, 10):
            proposed = refine(items, anchor, adjusted, mixed, known, strength, cap)
            hit = (proposed == gold[:, None]).any(1)
            report["trials"][f"{strength}/{cap}"] = {
                "hits": int(hit.sum()), "gained": int((hit & ~before).sum()),
                "lost": int((before & ~hit).sum()),
                "fold_delta": [int(hit[i].sum() - before[i].sum()) for _, i in folds]}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    np.savez_compressed(OUT / "oof_scores.npz", mixed_signal=mixed_signal, base=adjusted,
                        items=items, gold=gold, mixed_known=mixed_known)
    print(json.dumps(report), flush=True)


def compare_mixed():
    with np.load(OUT / "oof_scores.npz") as cold, np.load(JOINT_OUT / "oof_anchor.npz") as joint:
        items, gold, learned, cold_base = cold["items"], cold["gold"], cold["mixed_signal"], cold["base"]
        anchors, known, scores = joint["anchors"], joint["known"], joint["scores"]
        if not np.array_equal(gold, joint["gold"]) or not np.array_equal(known, cold["mixed_known"]):
            raise ValueError("The validation splits differ")
    before = (anchors == gold[:, None]).any(1)
    unseen = ~known[gold]
    report = dict(queries=int(unseen.sum()), v16_hits=int(before[unseen].sum()), trials={})
    folds = list(GroupKFold(4).split(gold, groups=gold))
    base = logit(scores.clip(1e-6, 1-1e-6))
    catalog_prior = normalized(items, cold_base, ~known[items])
    joint_prior = normalized(items, base, ~known[items])
    for blend in (0., .25, .5):
        for weight in (.1, .25, .5):
            prior = (1-blend) * joint_prior + blend * catalog_prior
            corrected = (1-weight) * prior + weight * learned
            for cap in (1, 2):
                ranked = refine(items, anchors, base, corrected, known, 1., cap)
                hit = (ranked == gold[:, None]).any(1)
                report["trials"][f"{blend}/{weight}/{cap}"] = {
                    "hits": int(hit[unseen].sum()), "gained": int((hit & ~before).sum()),
                    "lost": int((before & ~hit).sum()),
                    "fold_delta": [int(hit[t].sum() - before[t].sum()) for _, t in folds],
                }
    (OUT / "against_v16.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--export-test-scores", action="store_true")
    parser.add_argument("--compare-v16", action="store_true")
    parser.add_argument("--passages", action="store_true")
    parser.add_argument("--strength", type=float, default=.5)
    parser.add_argument("--cap", type=int, default=3)
    parser.add_argument("--catalog-weight", type=float, default=.25)
    args = parser.parse_args()
    if args.passages:
        OUT = OUT.with_name(OUT.name + "_passages")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.compare_v16:
        compare_mixed()
        return
    items, gold, indexed = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as data:
        ids, qids = data["item_ids"], data["query_ids"]
    catalog = records(DATA / "catalog.json")
    labeled = records(DATA / "train_gold.json")
    if ids.tolist() != [row["item_id"] for row in catalog]:
        raise ValueError("Validation score order differs from catalog order")
    known = np.isin(np.arange(len(ids)), indexed)
    valid_spans = Path("outputs/v07/valid_evidence_spans.npz") if args.passages else None
    original, rival, extra = read_features("valid", items, qids, valid_spans)
    x = features(original, rival, extra, ~known[items])
    if args.predict or args.export_test_scores:
        models = fit_specialists(x, items == gold[:, None], ~known[items])
        del x, original, rival, extra
        items, qids, test_ids, base, rival_scores = load_test_scores(V08)
        queries = records(DATA / "test_queries.json")
        if not np.array_equal(ids, test_ids) or qids.tolist() != [row["query_id"] for row in queries]:
            raise ValueError("Order of test scores differs from catalog or queries")
        known = np.isin(ids, [row["item_id"] for row in labeled])
        anchor = read_anchors(ANCHOR, qids, ids)
        test_spans = None
        if args.passages:
            from evidence_spans import span_features
            test_spans = OUT / "test_evidence_spans.npz"
            if not test_spans.is_file():
                span_features(catalog, queries, items.ravel(), np.arange(len(items)+1)*items.shape[1], test_spans)
        original, rival, extra = read_features("test", items, qids, test_spans)
        with np.load(JOINT_OUT / "test_scores.npz") as saved:
            if not np.array_equal(saved["items"], items) or not np.array_equal(saved["qids"], qids):
                raise ValueError("v16 scores do not match the test candidate order")
            prior = logit(saved["scores"].clip(1e-6, 1-1e-6))
        a, b = (np.empty(items.shape, dtype=np.float32) for _ in range(2))
        for start in range(0, len(items), 512):
            batch = slice(start, start + 512)
            x = features(original[batch], rival[batch], [e[batch] for e in extra], ~known[items[batch]])
            a[batch], b[batch] = model_scores(models, x)
        learned = .5 * (normalized(items, a, ~known[items]) + normalized(items, b, ~known[items]))
        if args.export_test_scores:
            combined = adjust(items, .7*base+.3*rival_scores, rival, catalog, queries)
            np.savez_compressed(OUT / "test_specialist_scores.npz", learned=learned,
                                catalog_prior=combined, items=items, qids=qids, known=known)
            return
        if args.catalog_weight:
            combined = adjust(items, .7*base+.3*rival_scores, rival, catalog, queries)
            prior = ((1-args.catalog_weight)*normalized(items, prior, ~known[items]) +
                     args.catalog_weight*normalized(items, combined, ~known[items]))
            learned = (1-args.strength)*prior + args.strength*learned
            out = refine(items, anchor, prior, learned, known, 1., args.cap)
        else:
            out = refine(items, anchor, prior, learned, known, args.strength, args.cap)
        SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
        submit(None, SUBMISSION, qids, ids[out])
        check(SUBMISSION, DATA)
        changes = {"queries": len(out), "changed": int((out != anchor).any(1).sum()),
                   "indexed_changes": int((out[known[anchor]] != anchor[known[anchor]]).sum())}
        (OUT / "changes.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf8")
        print(changes, flush=True)
        return
    by_query = {row["query_id"]: row for row in labeled}
    queries = [by_query[qid] for qid in qids]
    base = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rival_scores = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    adjusted = adjust(items, .7*base+.3*rival_scores, rival, catalog, queries)
    anchor = rank_unseen(items, adjusted, np.take_along_axis(items, ordered_positions(items, base)[:, :10], 1), known)
    with np.load(JOINT_OUT / "oof_anchor.npz") as cached:
        if not np.array_equal(gold, cached["gold"]):
            raise ValueError("The validation splits differ")
        mixed_known = cached["known"]
    mixed_x = features(original, rival, extra, ~mixed_known[items])
    validate(items, gold, known, x, adjusted, anchor, mixed_x, mixed_known)


if __name__ == "__main__":
    main()
