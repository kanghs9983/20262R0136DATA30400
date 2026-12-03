"""Save and combine sparse query-to-product score graphs without review text."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.special import logit


def save_graph(path, query_ids, item_ids, scored_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = [len(items) for items, _ in scored_rows]
    if len(lengths) != len(query_ids) or min(lengths, default=0) == 0:
        raise ValueError("Each query needs at least one candidate")
    np.savez_compressed(path, query_ids=np.asarray(query_ids, dtype=str),
        item_ids=np.asarray(item_ids, dtype=str), indptr=np.r_[0, np.cumsum(lengths)],
        indices=np.concatenate([items for items, _ in scored_rows]).astype(np.int32),
        scores=np.concatenate([scores for _, scores in scored_rows]).astype(np.float32))


def load_graph(path):
    with np.load(path, allow_pickle=False) as data:
        queries, items = data["query_ids"], data["item_ids"]
        graph = csr_matrix((data["scores"], data["indices"], data["indptr"]),
            shape=(len(queries), len(items)))
    if not np.isfinite(graph.data).all() or (np.diff(graph.indptr) < 1).any():
        raise ValueError(f"Invalid scores in {path}")
    return queries, items, graph


def normalized_weights(graph, logits):
    counts = np.diff(graph.indptr)
    maximum = np.maximum.reduceat(logits, graph.indptr[:-1])
    weights = np.exp(logits - np.repeat(maximum, counts))
    sums = np.add.reduceat(weights, graph.indptr[:-1])
    return weights / np.repeat(sums, counts)


def mix_graphs(rerank, hybrid, contextual=None, context_weight=0.0):
    """Mix row-normalized relevance estimates on the union of candidates."""
    left = rerank.copy()
    left.data = normalized_weights(left, .8 * logit(np.clip(left.data, 1e-6, 1 - 1e-6)))
    right = hybrid.copy()
    right.data = normalized_weights(right, 4 * np.log(np.maximum(right.data, 1e-8)))
    merged = .55 * left + .45 * right
    if contextual is not None and context_weight:
        context = contextual.copy()
        context.data = normalized_weights(context, 18 * context.data)
        merged = (1 - context_weight) * merged + context_weight * context
    merged.sort_indices()
    return merged


def competitive_weights(graph, capacity, iterations=25):
    """Reduce competition between queries via a soft per-product capacity."""
    logits = np.log(np.maximum(graph.data, 1e-12))
    price = np.zeros(graph.shape[1], dtype=np.float32)
    for _ in range(iterations):
        probs = normalized_weights(graph, logits - price[graph.indices])
        demand = np.bincount(graph.indices, weights=probs, minlength=graph.shape[1])
        price = np.maximum(0., price + .65 * np.log(np.maximum(demand, 1e-12) / capacity))
    return normalized_weights(graph, logits - price[graph.indices])


def rank_graph(graph, capacity=0.0, assignment=False):
    # The optional global match proposes a single candidate per row. The other
    # candidates come from the soft graph, so the output still allows duplicates
    # across queries and never drops a query due to a strict capacity constraint.
    data = competitive_weights(graph, capacity) if capacity else graph.data
    promoted = {}
    if assignment:
        costs = graph.copy()
        costs.data = 1 - np.log(np.maximum(data, 1e-12))
        rows, cols = min_weight_full_bipartite_matching(costs)
        promoted = dict(zip(rows, cols))
    predictions = []
    for row, (first, last) in enumerate(zip(graph.indptr[:-1], graph.indptr[1:])):
        candidates = graph.indices[first:last]
        ordered = candidates[np.lexsort((candidates, -data[first:last]))]
        if row in promoted:
            item = promoted[row]
            ordered = np.r_[item, ordered[ordered != item]]
        predictions.append(ordered[:10])
    return np.vstack(predictions)


def main():
    from main import submit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerank", type=Path)
    parser.add_argument("hybrid", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--context-weight", type=float, default=.30)
    parser.add_argument("--capacity", type=float, default=0.0)
    parser.add_argument("--assignment", action="store_true")
    parser.add_argument("--validation", type=Path, help="Validation CSV containing reference query IDs and labels")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.capacity < 0 or not 0 <= args.context_weight <= 1:
        parser.error("Capacity must be nonnegative and context-weight must be between zero and one")

    query_ids, item_ids, rerank = load_graph(args.rerank)

    def matching_graph(path):
        queries, items, graph = load_graph(path)
        if not np.array_equal(query_ids, queries) or not np.array_equal(item_ids, items):
            raise ValueError(f"Graph IDs or order differ: {path}")
        return graph

    context = matching_graph(args.context) if args.context else None
    mixed = mix_graphs(rerank, matching_graph(args.hybrid), context, args.context_weight)
    predictions = item_ids[rank_graph(mixed, args.capacity, args.assignment)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.validation:
        with args.validation.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if list(query_ids) != [row["query_id"] for row in rows]:
            raise ValueError("Validation reference queries differ")
        gold = np.asarray([row["gold"] for row in rows])
        hits = (predictions == gold[:, None]).any(axis=1)
        print(f"Recall@10 = {hits.mean():.6f} ({hits.sum()}/{len(hits)})")
        with args.out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "gold", "hit", "top10"])
            writer.writerows(zip(query_ids, gold, hits, map(" ".join, predictions)))
    else:
        submit(None, args.out, list(query_ids), predictions)
    print(args.out)


if __name__ == "__main__":
    main()
