"""Test explicit title, brand, model number, and unit evidence on hard candidates."""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from hybrid import dense_vectors
from main import load_encoder, queries, records, submit, top, words
from neural import encode
from score_graph import competitive_weights, load_graph, mix_graphs


TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
UNIT = re.compile(r'\b(\d+(?:\.\d+)?)\s*'
    r'(fl\.?\s*oz|ounces?|oz|inches|inch|in|cm|mm|ml|liters?|litres?|quarts?|qt|packs?|counts?|pcs|pieces?)\b')
PACK = re.compile(r"\b(?:pack|set|box)\s+of\s+(\d+)\b")
ALIASES = {
    "fl oz": ("volume", 29.5735), "fl. oz": ("volume", 29.5735), "floz": ("volume", 29.5735),
    "oz": ("ounces", 1), "ounce": ("ounces", 1), "ounces": ("ounces", 1),
    "in": ("length", 25.4), "inch": ("length", 25.4), "inches": ("length", 25.4),
    "cm": ("length", 10), "mm": ("length", 1), "ml": ("volume", 1),
    "liter": ("volume", 1000), "liters": ("volume", 1000),
    "litre": ("volume", 1000), "litres": ("volume", 1000),
    "qt": ("volume", 946.35), "quart": ("volume", 946.35), "quarts": ("volume", 946.35),
}
COLORS = frozenset("black white red blue green yellow purple pink orange gray grey silver gold brown beige navy ivory".split())


def normalize(text):
    return unicodedata.normalize("NFKC", text).lower()


def tokens(text):
    return TOKEN.findall(text)


def bigrams(terms):
    return set(zip(terms, terms[1:]))


def units(text):
    result = {}
    for value, unit in UNIT.findall(text):
        group, multiplier = ALIASES.get(" ".join(unit.split()), ("count", 1))
        result.setdefault(group, set()).add(round(float(value) * multiplier, 2))
    for value in PACK.findall(text):
        result.setdefault("count", set()).add(float(value))
    return result


def codes(terms):
    return {t for t in terms if len(t) >= 4 and any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}


def product_evidence(row):
    title = normalize(words(row["title"]))
    title_terms = tokens(title)
    store = tuple(tokens(normalize(words(row["store"]))))
    metadata = " ".join([title, normalize(words(row.get("features")))[:1200]])
    full = set(tokens(metadata))
    return set(title_terms), bigrams(title_terms), store, full, units(metadata), codes(full), full & COLORS


def review_evidence(row):
    parts = [normalize(words(review)) for review in row["reviews"]]
    token_lists = [tokens(part) for part in parts]
    review_terms = [set(ts) for ts in token_lists]
    terms = Counter(term for review in review_terms for term in review)
    phrases = set().union(*(bigrams(ts) for ts in token_lists))
    brand_texts = [" " + " ".join(ts) + " " for ts in token_lists]
    return terms, phrases, review_terms, brand_texts, units(" ".join(parts)), codes(terms), terms.keys() & COLORS


def pair_features(query, product, idf, title_weight):
    terms, phrases, review_terms, brand_texts, q_units, q_codes, q_colors = query
    title, title_phrases, store, metadata, d_units, d_codes, d_colors = product
    matched = title & terms.keys()
    weighted = sum(idf[t] for t in matched)
    repeated = sum(idf[t] * min(terms[t], 3) for t in matched)
    strong = max((idf[t] for t in matched), default=0.)
    coverage = max((len(review & title) for review in review_terms), default=0)
    exact_phrases = phrases & title_phrases
    brand = 0
    if store and len(store) <= 5 and max(len(t) for t in store) >= 3:
        store_phrase = " " + " ".join(store) + " "
        brand = sum(store_phrase in text for text in brand_texts)
    numeric_matches, numeric_conflicts = 0, 0
    for group in q_units.keys() & d_units.keys():
        shared = any(abs(x - y) <= max(.05, .02 * max(x, y))
            for x in q_units[group] for y in d_units[group])
        numeric_matches += int(shared)
        numeric_conflicts += int(not shared)
    return [weighted, weighted / max(1., title_weight), repeated, strong, len(matched),
        len(matched) / max(1, len(title)), coverage, len(exact_phrases),
        sum(min(idf[a], idf[b]) for a, b in exact_phrases),
        sum(idf.get(term, 0.) for term in metadata & terms.keys()), len(title),
        brand, numeric_matches, numeric_conflicts, len(q_codes & d_codes),
        len(q_colors & d_colors), int(bool(q_colors and d_colors and not q_colors & d_colors))]


def rank_evidence(candidate_rows, weight_rows, evidence, strength):
    predictions = []
    for items, prior, raw in zip(candidate_rows, weight_rows, evidence):
        logits = np.log(np.maximum(prior, 1e-12))
        lower, median, upper = np.quantile(raw, [.25, .50, .75])
        logits[:len(raw)] += strength * np.clip((raw - median) / max(.5, (upper - lower) / 1.349), -4., 4.)
        predictions.append(items[np.lexsort((items, -logits))[:10]])
    return np.vstack(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--train-limit", type=int, default=8000)
    parser.add_argument("--shortlist", type=int, default=128)
    parser.add_argument("--blend", type=float, default=.25)
    parser.add_argument("--capacity", type=float,
        help="Override the competition capacity, normally 2.5 target queries per catalog item")
    args = parser.parse_args()
    if args.train_limit < 100 or args.shortlist < 10:
        parser.error("Require at least 100 labeled queries and 10 candidates")
    if not 0 <= args.blend <= 4 or (args.capacity is not None and not 0 <= args.capacity <= 4):
        parser.error("Blend and capacity must be between 0 and 4")
    threadpool_limits(limits=4)
    import torch
    torch.set_num_threads(4)
    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    lookup = {row["item_id"]: i for i, row in enumerate(catalog)}
    if args.predict:
        train, target = labeled, records(args.data / "test_queries.json")
        suffix = "test"
    else:
        fit, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
            .split(labeled, groups=[row["item_id"] for row in labeled]))
        train, target = [labeled[i] for i in fit], [labeled[i] for i in held]
        suffix = "valid"
    state, weighted = load_encoder(args.encoder, catalog, train, lookup)
    rng = np.random.default_rng(42)
    train = [train[i] for i in rng.choice(len(train), min(len(train), args.train_limit), replace=False)]
    q = dense_vectors(state, queries(train))
    d = encode(state["model"], weighted)
    gold = np.array([lookup[row["item_id"]] for row in train])
    products = [product_evidence(row) for row in catalog]
    df = Counter(term for product in products for term in sorted(product[0]))
    idf = {key: float(np.log1p(len(catalog) / count)) for key, count in df.items()}
    title_weights = [sum(idf[t] for t in product[0]) for product in products]

    def score_pairs(review, items):
        return [pair_features(review, products[item], idf, title_weights[item]) for item in items]

    features, labels = [], []
    print(f"Mining competitors for {len(train):,} labeled queries", flush=True)
    for i in range(0, len(train), 128):
        score = q[i:i + 128] @ d.T
        answer = gold[i:i + len(score)]
        score[np.arange(len(score)), answer] = -np.inf
        negatives = top(score, 8)
        for row, hit, wrong in zip(train[i:i + len(score)], answer, negatives):
            features.extend(score_pairs(review_evidence(row), [hit, *wrong]))
            labels.extend([1, *([0] * len(wrong))])
    model = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=15, learning_rate=.08,
        l2_regularization=3., random_state=42, early_stopping=False)
    model.fit(np.asarray(features, dtype=np.float32), labels, sample_weight=np.where(np.asarray(labels), 8., 1.))
    print(f"Trained explicit evidence ranker on {len(train):,} labeled queries", flush=True)

    query_ids = [row["query_id"] for row in target]

    def aligned(source):
        query, items, graph = load_graph(args.graphs / f"{source}_{suffix}" / "graph.npz")
        if query.tolist() != query_ids or items.tolist() != list(lookup):
            raise ValueError(f"Graph order differs for {source}")
        return graph

    base = mix_graphs(aligned("rerank"), aligned("hybrid"), aligned("context"), .45)
    # Preserve the validated capacity-to-density ratio for the larger test set.
    capacity = args.capacity if args.capacity is not None else 2.5 * len(target) / len(catalog)
    base_weights = competitive_weights(base, capacity) if capacity else base.data
    candidate_rows, weight_rows, scores = [], [], []
    for first in range(0, len(target), 64):
        features, lengths = [], []
        for i, row in enumerate(target[first:first + 64], first):
            start, end = base.indptr[i:i + 2]
            items, weights = base.indices[start:end], base_weights[start:end]
            ranked = np.lexsort((items, -weights))
            candidate_rows.append(items[ranked])
            weight_rows.append(weights[ranked])
            selected = items[ranked[:args.shortlist]]
            lengths.append(len(selected))
            features.extend(score_pairs(review_evidence(row), selected))
        raw = model.decision_function(np.asarray(features, dtype=np.float32))
        scores.extend(np.split(raw, np.cumsum(lengths[:-1])))
        if len(scores) % 4096 == 0:
            print(f"Scored {len(scores):,}/{len(target):,} queries", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.predict:
        item_ids = np.asarray(list(lookup))
        predictions = item_ids[rank_evidence(candidate_rows, weight_rows, scores, args.blend)]
        path = args.out / "predictions_attribute.csv"
        submit(None, path, query_ids, predictions)
        (args.out / "settings.json").write_text(json.dumps({"queries": len(target), "trained": len(train),
            "capacity": capacity, "blend": args.blend, "shortlist": args.shortlist}, indent=2), encoding="utf-8")
        print(path, flush=True)
        return

    tune = np.zeros(len(target), dtype=bool)
    tune[np.random.default_rng(400).choice(len(target), 512, replace=False)] = True
    answers = np.array([lookup[row["item_id"]] for row in target])
    metrics = {}
    for strength in sorted({0., .15, .25, .45, .65, 1., args.blend}):
        pred = rank_evidence(candidate_rows, weight_rows, scores, strength)
        hits = (pred == answers[:, None]).any(axis=1)
        metrics[str(strength)] = {"sample": float(hits[tune].mean()),
            "remainder": float(hits[~tune].mean()), "full": float(hits.mean())}
    print(json.dumps(metrics), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
