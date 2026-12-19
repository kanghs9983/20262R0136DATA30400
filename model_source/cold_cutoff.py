"""Learn the top-ten boundary among candidates without reference reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from catalog_history import OUT as HISTORY, v22_cases
from catalog_timeline import refine
from cold_ranking import features, model_scores, normalized, read_features
from history_refinement import CATALOG_MARGIN, CATALOG_WEIGHT, SUBMISSION as V23_CSV
from memory_expansion import V08, fit_model
from metadata_allocation import COLD_OUT, DATA, JOINT_OUT, OUT as V22, V04, prior_scores
from review_metadata_ranker import V18
from slot_allocation import ordered_positions
from v04_rival_fusion import read_anchors


OUT = Path("outputs/v24_cold_cutoff")
CANDIDATE_LIMIT = 48


def fit_boundary(x, items, eligible, gold, ranking):
    target = items == gold[:, None]
    use = (target & eligible).any(1)
    eligible, target, x = eligible[use], target[use], x[use]
    order = ordered_positions(items[use], np.where(eligible, ranking[use], -np.inf))
    positions = order.argsort(1)
    keep = eligible & ((positions < CANDIDATE_LIMIT) | target)
    gold_rank = positions[target]
    # Give ambiguous groups more influence than queries with an obvious first hit.
    weight = np.where((gold_rank >= 3) & (gold_rank < CANDIDATE_LIMIT), 1.6, 1.)
    ranker = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=12,
        n_estimators=180, learning_rate=.035, num_leaves=19, min_child_samples=65,
        reg_lambda=10, colsample_bytree=.8, random_state=2424, verbosity=-1, n_jobs=5)
    count = keep.sum(1)
    ranker.fit(x[keep], target[keep].astype(np.int8), group=count, sample_weight=np.repeat(weight, count))
    return ranker, fit_model(x[keep], target[keep])


def evidence(stage, items, qids):
    spans = (Path("outputs/v07/valid_evidence_spans.npz") if stage == "valid" else
             COLD_OUT / "test_evidence_spans.npz")
    original, rival, extra = read_features(stage, items, qids, spans)
    with np.load(HISTORY / f"{'validation' if stage == 'valid' else 'test'}_features.npz") as saved:
        if not np.array_equal(saved["items"], items):
            raise ValueError("Catalog history and cutoff candidates differ")
        if stage == "test" and not np.array_equal(saved["qids"], qids):
            raise ValueError("Catalog history and cutoff queries differ")
        extra.append(saved["features"])
    return original, rival, extra


def validation_cases(items, gold):
    with np.load(V22 / "oof_catalog_timeline.npz") as early, np.load(HISTORY / "oof_scores.npz") as late:
        if any(not np.array_equal(s["items"], items) or not np.array_equal(s["gold"], gold) for s in (early, late)):
            raise ValueError("The cutoff model requires aligned timeline scores")
        timeline, neighbor = early["scores"], late["scores"]
    cases = v22_cases(items, gold, timeline)
    with np.load(V22 / "oof_scores.npz") as joint, np.load(V18 / "adaptive_oof_scores.npz") as cold:
        for name, (known, start) in cases.items():
            prior = cold["cold_prob"] if name == "cold" else joint[name+"_prior"]
            anchor = refine(items, known, start, neighbor, timeline, CATALOG_WEIGHT, CATALOG_MARGIN)
            yield name, known, anchor, guard_score(items, known, prior, timeline, neighbor)


def guard_score(items, known, prior, timeline, neighbor):
    eligible = ~known[items]
    old = normalized(items, np.log(prior.clip(min=1e-7)), eligible)
    dates = ((1-CATALOG_WEIGHT)*normalized(items, timeline, eligible) +
             CATALOG_WEIGHT*normalized(items, neighbor, eligible))
    return .60*old + .40*dates


def cutoff_swap(items, known, anchor, merit, margin, cap):
    allowed = ~known[items]
    positions = items[:, :, None] == anchor[:, None, :]
    current = allowed & positions.any(2)
    other = allowed & ~current
    output = anchor.copy()
    rows = np.arange(len(items))
    for _ in range(cap):
        add = np.where(other, merit, -np.inf).argmax(1)
        drop = np.where(current, merit, np.inf).argmin(1)
        change = other[rows, add] & current[rows, drop] & (merit[rows, add] > merit[rows, drop]+margin)
        keep = rows[change]
        output[keep, positions[keep, drop[keep]].argmax(1)] = items[keep, add[keep]]
        other[keep, add[keep]] = False
        current[keep, drop[keep]] = False
    return output


def combine(items, known, ranker, classifier):
    eligible = ~known[items]
    return .65*normalized(items, ranker, eligible) + .35*normalized(items, classifier, eligible)


def evaluate(items, gold, training, rank, raw):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    cases = list(validation_cases(items, gold))
    scores = {name: np.empty((2, *items.shape), dtype=np.float32) for name, *_ in cases}
    original, rival, extra = raw
    for fold, (fit, held) in enumerate(folds, 1):
        seen = training[items[fit]]
        x = features(original[fit], rival[fit], [part[fit] for part in extra], ~seen)
        models = fit_boundary(x, items[fit], ~seen, gold[fit], rank[fit])
        del x
        for name, known, _, _ in cases:
            batch = features(original[held], rival[held], [part[held] for part in extra], ~known[items[held]])
            scores[name][:, held] = model_scores(models, batch)
        print(f"Cutoff fold {fold}/4", flush=True)
    report = {}
    for name, known, anchor, guard in cases:
        before = (anchor == gold[:, None]).any(1) & ~known[gold]
        predictions = combine(items, known, *scores[name])
        trials = {}
        for weight in (.25, .50, .75, 1.):
            merit = (1-weight)*guard + weight*predictions
            for margin, cap in ((.03, 1), (.08, 1), (.15, 1), (.08, 2), (.15, 2)):
                result = cutoff_swap(items, known, anchor, merit, margin, cap)
                hit = (result == gold[:, None]).any(1) & ~known[gold]
                trials[f"{weight}/{margin}/{cap}"] = {"delta": int(hit.sum()-before.sum()),
                    "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                    "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
        report[name] = {"v23_unindexed_hits": int(before.sum()), "trials": trials}
        print(name, int(before.sum()), sorted(trials.items(), key=lambda p: (-p[1]["delta"], p[1]["lost"]))[:5], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def predict(models, ids, weight, margin, cap):
    with np.load(JOINT_OUT / "test_scores.npz") as saved:
        items, qids, probability = (saved[key] for key in ("items", "qids", "scores"))
    with np.load(COLD_OUT / "test_specialist_scores.npz") as saved:
        if not np.array_equal(items, saved["items"]) or not np.array_equal(qids, saved["qids"]):
            raise ValueError("Test shortlist differs from the specialist candidates")
        known, prior, signal = (saved[key] for key in ("known", "catalog_prior", "learned"))
    prior = prior_scores(items, probability, prior, signal, known)
    anchors = read_anchors(V23_CSV, qids, ids)
    original, rival, extra = evidence("test", items, qids)
    predictions = np.empty(items.shape, dtype=np.float32)
    for first in range(0, len(items), 384):
        batch = slice(first, first+384)
        eligible = ~known[items[batch]]
        x = features(original[batch], rival[batch], [part[batch] for part in extra], eligible)
        predictions[batch] = combine(items[batch], known, *model_scores(models, x))
    with np.load(V22 / "test_catalog_timeline.npz") as early, np.load(HISTORY / "test_scores.npz") as late:
        if any(not np.array_equal(s["items"], items) or not np.array_equal(s["qids"], qids) for s in (early, late)):
            raise ValueError("The test timeline candidates do not match the cutoff candidates")
        guard = guard_score(items, known, prior, early["scores"], late["scores"])
    result = cutoff_swap(items, known, anchors, (1-weight)*guard + weight*predictions, margin, cap)
    np.savez_compressed(OUT / "test_selection.npz", items=items, qids=qids, known=known, output=result)
    print("Cold cutoff changes", int((result != anchors).any(1).sum()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--weight", type=float, default=.5)
    parser.add_argument("--margin", type=float, default=.08)
    parser.add_argument("--cap", type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, indexed = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids, qids = saved["item_ids"], saved["query_ids"]
    raw = evidence("valid", items, qids)
    base = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rival = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    rank = .7*base + .3*rival
    training = np.isin(np.arange(len(ids)), indexed)
    if args.export_test:
        original, rival, extra = raw
        x = features(original, rival, extra, ~training[items])
        models = fit_boundary(x, items, ~training[items], gold, rank)
        del x, raw, original, rival, extra
        predict(models, ids, args.weight, args.margin, args.cap)
    else:
        evaluate(items, gold, training, rank, raw)


if __name__ == "__main__":
    main()
