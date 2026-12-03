"""Combine two ranked lists and write a validation or Kaggle CSV."""
import argparse
import csv
from pathlib import Path

from main import submit


def read_predictions(path, validation):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            query = row["query_id"]
            gold = row["gold"] if validation else None
            if validation:
                items = row["top10"].split()
            else:
                items = [row[f"item_id_{i}"] for i in range(1, 11)]
            valid_items = len(items) == 10 and len(set(items)) == 10 and all(items)
            if not query or query in rows or not valid_items:
                raise ValueError(f"Invalid ranked list in {path} for query {query}")
            rows[query] = gold, items
    if not rows:
        raise ValueError(f"No predictions in {path}")
    return rows


def fuse(left, right, out, validation):
    first = read_predictions(left, validation)
    second = read_predictions(right, validation)
    if first.keys() != second.keys():
        raise ValueError("Input files must contain the same query IDs")
    predictions, gold = [], []
    for query, (answer, left_items) in first.items():
        other_answer, right_items = second[query]
        if answer != other_answer:
            raise ValueError(f"Different validation labels for {query}")
        scores = {}
        for items in (left_items, right_items):
            for rank, item in enumerate(items, start=1):
                scores[item] = scores.get(item, 0) + 1 / (6 + rank)
        predictions.append(sorted(scores, key=lambda item: (-scores[item], item))[:10])
        gold.append(answer)
    out.parent.mkdir(parents=True, exist_ok=True)
    if validation:
        hits = [answer in items for answer, items in zip(gold, predictions)]
        with out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "gold", "hit", "top10"])
            writer.writerows(zip(first, gold, hits, map(" ".join, predictions)))
        print(f"Fusion Recall@10 = {sum(hits) / len(hits):.6f} ({sum(hits)}/{len(hits)})")
    else:
        submit(None, out, list(first), predictions)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    fuse(args.left, args.right, args.out, args.validation)
