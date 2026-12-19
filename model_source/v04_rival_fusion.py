"""Rerank v04's unseen products using evidence against similar candidates."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from main import records, submit


def rank_unseen(items, scores, anchors, known):
    if not (anchors[:, :, None] == items[:, None, :]).any(axis=2).all():
        raise ValueError("An anchor product is missing from its query's candidate pool")
    order = np.lexsort((items, -scores), axis=1)
    ranked = np.take_along_axis(items, order, axis=1)
    result = anchors.copy()
    for i, (anchor, candidates) in enumerate(zip(anchors, ranked)):
        replace_here = ~known[anchor]
        unseen = candidates[~known[candidates]]
        result[i, replace_here] = unseen[:replace_here.sum()]
    return result


def refine(items, baseline, rival, anchors, known):
    return rank_unseen(items, .7 * baseline + .3 * rival, anchors, known)


def validate(data, baseline_dir, rival_dir):
    cache = baseline_dir / "valid_features.npz"
    items, gold, known_items = validation_inputs(cache, data / "train_gold.json")
    with np.load(cache, allow_pickle=False) as features:
        known = np.isin(np.arange(len(features["item_ids"])), known_items)
    baseline = np.load(baseline_dir / "oof_rank_scores_ensemble_relative.npy", allow_pickle=False).reshape(items.shape)
    rival = np.load(rival_dir / "oof_rank_scores_ensemble_relative_rivals.npy", allow_pickle=False).reshape(items.shape)
    anchor_order = np.lexsort((items, -baseline), axis=1)[:, :10]
    anchors = np.take_along_axis(items, anchor_order, axis=1)
    before = (anchors == gold[:, None]).any(axis=1)
    after = (refine(items, baseline, rival, anchors, known) == gold[:, None]).any(axis=1)
    folds = GroupKFold(4).split(gold, groups=gold)
    result = {
        "queries": len(gold),
        "v04_hits": int(before.sum()),
        "refined_hits": int(after.sum()),
        "recall_at_10": float(after.mean()),
        "hit_change_by_fold": [int(after[test].sum() - before[test].sum()) for _, test in folds],
    }
    report = json.dumps(result, indent=2)
    (rival_dir / "v04_rival_fixed_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def load_test_scores(score_dir):
    with np.load(score_dir / "test_rank_scores_ensemble_relative.npz", allow_pickle=False) as data:
        query_ids, item_ids = data["query_ids"], data["item_ids"]
        items, ends, baseline = data["items"], data["ends"], data["scores"]
    with np.load(score_dir / "test_rank_scores_ensemble_relative_rivals.npz", allow_pickle=False) as data:
        for key, expected in (("query_ids", query_ids), ("item_ids", item_ids), ("items", items), ("ends", ends)):
            if not np.array_equal(data[key], expected):
                raise ValueError(f"The v04 and rival score caches disagree on {key}")
        rival = data["scores"]
    if np.any(np.diff(ends) != ends[1]):
        raise ValueError("v04 rival fusion requires a fixed-size candidate shortlist")
    items = items.reshape(len(query_ids), -1)
    return items, query_ids, item_ids, baseline.reshape(items.shape), rival.reshape(items.shape)


def read_anchors(path, query_ids, item_ids):
    lookup = {product: index for index, product in enumerate(item_ids)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    if [row[0] for row in rows] != query_ids.tolist():
        raise ValueError("The reference submission has different queries or order")
    return np.array([[lookup[product] for product in row[1:]] for row in rows], dtype=np.int32)


def predict(args):
    items, query_ids, item_ids, baseline, rival = load_test_scores(args.rival_dir)
    anchors = read_anchors(args.anchor, query_ids, item_ids)
    known = np.isin(item_ids, [row["item_id"] for row in records(args.data / "train_gold.json")])
    refined = refine(items, baseline, rival, anchors, known)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submit(None, args.output, query_ids, item_ids[refined])
    check(args.output, args.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/v04"))
    parser.add_argument("--rival-dir", type=Path, default=Path("outputs/v08"))
    parser.add_argument("--anchor", type=Path, default=Path("submission/v04_stacked_fusion/2024320335_final.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/v08/predictions_v04_rival_fusion.csv"))
    args = parser.parse_args()
    if args.action == "validate":
        validate(args.data, args.baseline_dir, args.rival_dir)
    else:
        predict(args)


if __name__ == "__main__":
    main()
