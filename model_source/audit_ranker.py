"""Check ranking improvements while holding the training-product allocation fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def audit(items, gold, training_items, baseline, candidate):
    training_product = np.isin(items, training_items)
    baseline_top = np.lexsort((items, -baseline), axis=1)[:, :10]
    candidate_top = np.lexsort((items, -candidate), axis=1)[:, :10]
    allocation = np.take_along_axis(training_product, baseline_top, axis=1).sum(axis=1)[:, None]

    order = np.lexsort((items, -candidate), axis=1)
    ordered_groups = np.take_along_axis(training_product, order, axis=1)
    within_group_rank = np.where(ordered_groups, ordered_groups.cumsum(axis=1),
        (~ordered_groups).cumsum(axis=1))
    keep = within_group_rank <= np.where(ordered_groups, allocation, 10 - allocation)
    restricted = order[keep].reshape(len(items), 10)
    removed = ~np.any(baseline_top[:, :, None] == candidate_top[:, None, :], axis=2)
    removed_known = removed & np.take_along_axis(training_product, baseline_top, axis=1)

    def hits(top):
        return int((np.take_along_axis(items, top, axis=1) == gold[:, None]).any(1).sum())

    return {"queries": len(items), "baseline_hits": hits(baseline_top), "candidate_hits": hits(candidate_top),
        "fixed_allocation_hits": hits(restricted), "removed_candidates": int(removed.sum()),
        "removed_training_products": int(removed_known.sum())}


def validation_inputs(feature_path, label_path):
    labeled = json.loads(label_path.read_text(encoding="utf-8-sig"))
    fit, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(
        labeled, groups=[row["item_id"] for row in labeled]))
    with np.load(feature_path, allow_pickle=False) as features:
        if features["query_ids"].tolist() != [labeled[i]["query_id"] for i in held]:
            raise ValueError("Feature cache has different validation queries or order")
        lengths = np.diff(features["ends"])
        if len(lengths) != len(held) or lengths[0] < 10 or np.any(lengths != lengths[0]):
            raise ValueError("The audit requires a fixed shortlist of at least ten products per query")
        items = features["items"].reshape(len(held), -1)
        item_index = {product: index for index, product in enumerate(features["item_ids"])}
    gold = np.array([item_index[labeled[i]["item_id"]] for i in held])
    known = np.array([item_index[labeled[i]["item_id"]] for i in fit])
    return items, gold, known


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline out-of-fold scores")
    parser.add_argument("candidate", type=Path, help="Candidate out-of-fold scores on the same shortlist")
    parser.add_argument("--features", type=Path, default=Path("outputs/v04/valid_features.npz"))
    parser.add_argument("--labels", type=Path, default=Path("data/train_gold.json"))
    args = parser.parse_args()
    items, gold, known = validation_inputs(args.features, args.labels)
    baseline = np.load(args.baseline, allow_pickle=False).reshape(items.shape)
    candidate = np.load(args.candidate, allow_pickle=False).reshape(items.shape)
    print(json.dumps(audit(items, gold, known, baseline, candidate), indent=2))


if __name__ == "__main__":
    main()
