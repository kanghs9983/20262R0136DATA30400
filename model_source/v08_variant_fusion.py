"""Refine v08 using comparable specifications and agreement across reviews."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from main import records, submit
from v04_rival_fusion import load_test_scores, rank_unseen, read_anchors, refine
from variant_specs import score_specifications


def rival_evidence(path, query_ids, items):
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data["query_ids"], query_ids)
                or not np.array_equal(data["items"], items.ravel())):
            raise ValueError("Rival evidence and candidate rank scores have different inputs")
        return data["features"].reshape(*items.shape, -1)


def adjust(items, baseline, evidence, catalog, queries):
    order = np.lexsort((items, -baseline), axis=1)
    near = order[:, :48]
    limits = np.take_along_axis(baseline, order[:, [9, 24]], axis=1)
    spread = np.maximum(limits[:, [0]] - limits[:, [1]], .05)
    closeness = np.maximum(evidence[:, :, 0] - .3, 0.)
    margin = np.maximum(evidence[:, :, 6], 0.)
    review_votes = np.maximum(evidence[:, :, 8], 1.)
    adjusted = baseline + .4 * spread * closeness * margin * review_votes
    specs = score_specifications(catalog, queries, np.take_along_axis(items, near, axis=1))
    near_scores = np.take_along_axis(adjusted, near, axis=1) + .2 * spread * specs
    np.put_along_axis(adjusted, near, near_scores, axis=1)
    return adjusted


def validate(args, catalog, labeled):
    cache = args.baseline_dir / "valid_features.npz"
    items, gold, known_items = validation_inputs(cache, args.data / "train_gold.json")
    with np.load(cache, allow_pickle=False) as data:
        item_ids, query_ids = data["item_ids"], data["query_ids"]
    if item_ids.tolist() != [item["item_id"] for item in catalog]:
        raise ValueError("Catalog order differs from validation scores")
    known = np.isin(np.arange(len(item_ids)), known_items)
    labeled_by_id = {row["query_id"]: row for row in labeled}
    queries = [labeled_by_id[query_id] for query_id in query_ids]
    v04 = np.load(args.baseline_dir / "oof_rank_scores_ensemble_relative.npy", allow_pickle=False).reshape(items.shape)
    rivals = np.load(args.v08_dir / "oof_rank_scores_ensemble_relative_rivals.npy", allow_pickle=False).reshape(items.shape)
    anchor_order = np.lexsort((items, -v04), axis=1)[:, :10]
    v04_anchors = np.take_along_axis(items, anchor_order, axis=1)
    v08_anchors = refine(items, v04, rivals, v04_anchors, known)
    evidence = rival_evidence(args.v08_dir / "valid_rivals.npz", query_ids, items)
    adjusted = adjust(items, .7 * v04 + .3 * rivals, evidence, catalog, queries)
    ranked = rank_unseen(items, adjusted, v08_anchors, known)
    before = (v08_anchors == gold[:, None]).any(axis=1)
    after = (ranked == gold[:, None]).any(axis=1)
    result = {"queries": len(gold), "v08_hits": int(before.sum()), "refined_hits": int(after.sum()),
        "recall_at_10": float(after.mean()),
        "hit_change_by_fold": [int(after[test].sum() - before[test].sum())
            for _, test in GroupKFold(4).split(gold, groups=gold)]}
    report = json.dumps(result, indent=2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_fusion_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def predict(args, catalog, labeled):
    items, query_ids, item_ids, v04, rivals = load_test_scores(args.v08_dir)
    queries = records(args.data / "test_queries.json")
    if (item_ids.tolist() != [item["item_id"] for item in catalog]
            or query_ids.tolist() != [query["query_id"] for query in queries]):
        raise ValueError("Test query or catalog order differs from the v08 scores")
    anchor = read_anchors(args.anchor, query_ids, item_ids)
    known = np.isin(item_ids, [row["item_id"] for row in labeled])
    evidence = rival_evidence(args.v08_dir / "test_rivals.npz", query_ids, items)
    adjusted = adjust(items, .7 * v04 + .3 * rivals, evidence, catalog, queries)
    ranked = rank_unseen(items, adjusted, anchor, known)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "predictions_v08_variant_fusion.csv"
    submit(None, path, query_ids, item_ids[ranked])
    check(path, args.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/v04"))
    parser.add_argument("--v08-dir", type=Path, default=Path("outputs/v08"))
    parser.add_argument("--anchor", type=Path, default=Path("submission/v08_v04_rival_fusion/2024320335_final.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v09"))
    args = parser.parse_args()
    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    if args.action == "validate":
        validate(args, catalog, labeled)
    else:
        predict(args, catalog, labeled)


if __name__ == "__main__":
    main()
