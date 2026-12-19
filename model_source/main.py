import argparse
import csv
import json
import random
import hashlib
import time
import platform
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize


def records(path):
    raw = path.read_text(encoding="utf-8-sig")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array or JSON lines")
    return rows


def words(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(words(value.get(k)) for k in ("title", "text", "review_text", "body", "summary", "reviewText"))
    if isinstance(value, list):
        return " ".join(map(words, value))
    return ""


def queries(rows):
    result = []
    for row in rows:
        reviews = row["reviews"]
        if len(reviews) != 5 or not all(words(r).strip() for r in reviews):
            raise ValueError(f"Check review text fields for {row['query_id']}")
        result.append(words(reviews))
    return result


def top(scores, k=10):
    # Partial selection avoids sorting all 50,000 products for every query.
    # Explicit boundary ties retain exactly the original catalog-order rule.
    k = min(k, scores.shape[1])
    thresholds = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k]
    result = []
    for row, threshold in zip(scores, thresholds):
        above = np.flatnonzero(row > threshold)
        ties = np.flatnonzero(row == threshold)[:k - len(above)]
        chosen = np.concatenate([above, ties])
        result.append(chosen[np.lexsort((chosen, -row[chosen]))])
    return np.array(result)


def learn_scale(q, docs, gold):
    # Fine-tune a diagonal bilinear scoring layer, using in-batch hard negatives.
    scale = np.ones(docs.shape[1], dtype=np.float32)
    rng = np.random.default_rng(42)
    for _ in range(5):
        for batch in np.array_split(rng.permutation(len(q)), max(1, (len(q) + 63) // 64)):
            positives = docs[gold[batch]]
            scores = (q[batch] * scale) @ positives.T
            scores[gold[batch, None] == gold[batch][None, :]] = -np.inf
            valid = np.isfinite(scores).any(axis=1)
            if not valid.any():
                continue
            negative = positives[scores.argmax(axis=1)]
            diff = (q[batch] * (positives - negative))[valid]
            weight = 1 / (1 + np.exp(np.clip(10 * (diff @ scale), -60, 60)))
            scale += 0.2 * (10 * (diff * weight[:, None]).mean(axis=0) - 0.001 * (scale - 1))
    return scale


def catalog_texts(catalog, mode="metadata"):
    fields = ("title",) if mode == "title" else ("title", "title", "store", "features", "description")
    return [" ".join(words(row.get(field)) for field in fields) for row in catalog]


def bm25_index(counts):
    weighted = counts.copy()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log1p((len(lengths) - df + 0.5) / (df + 0.5))
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    weighted.data *= 2.2 / (weighted.data + np.repeat(norm, np.diff(counts.indptr)))
    return weighted.multiply(idf.astype(np.float32)).T.tocsr()


def fit_encoder(docs, train, lookup, args, supervised, vec=None, counts=None):
    from neural import fit_dense, fit_ltr

    if vec is None:
        vec = CountVectorizer(dtype=np.float32, token_pattern=r"(?u)\b\w+\b", max_features=40000)
        counts = vec.fit_transform(docs)
    tf = TfidfTransformer(sublinear_tf=True)
    weighted = tf.fit_transform(counts).astype(np.float32).tocsr()
    # Catalog-only pretraining is reusable across validation and prediction.
    fingerprint = hashlib.sha256(json.dumps({
        "docs": docs, "vocabulary": {k: int(v) for k, v in vec.vocabulary_.items()}, "dim": args.dimensions,
        "epochs": args.dense_epochs, "batch": args.batch_size,
        "lr": args.learning_rate, "version": 1,
    }, sort_keys=True).encode()).hexdigest()[:16]
    args.cache.mkdir(parents=True, exist_ok=True)
    cache = args.cache / f"dense_{fingerprint}.joblib"
    if cache.exists():
        model, dense_history = joblib.load(cache)
        print(f"Loaded catalog-only dense encoder: {cache}", flush=True)
    else:
        model, dense_history = fit_dense(weighted, args.dimensions,
            args.dense_epochs, args.batch_size, args.learning_rate)
        joblib.dump((model, dense_history), cache)
    ltr_history = []
    if supervised:
        train_counts = vec.transform(queries(train))
        train_vectors = tf.transform(train_counts).astype(np.float32).tocsr()
        gold = np.array([lookup[str(r["item_id"])] for r in train])
        index = bm25_index(counts)
        negatives = []
        for i in range(0, len(train), 32):
            scores = (train_counts[i:i + 32] @ index).toarray()
            scores[np.arange(len(scores)), gold[i:i + len(scores)]] = -np.inf
            negatives.extend(np.argmax(scores, axis=1))
        model, ltr_history = fit_ltr(model, train_vectors, weighted, gold,
            np.array(negatives), args.ltr_epochs, args.batch_size, args.learning_rate)
    return {
        "vectorizer": vec, "tfidf": tf, "model": model,
        "item_ids": list(lookup),
        "train_query_ids": [r["query_id"] for r in train] if supervised else [],
        "document_mode": args.document_mode,
        "dense_loss": dense_history, "ltr_loss": ltr_history,
    }, weighted


def load_encoder(path, catalog, train, lookup):
    state = joblib.load(path)
    if state["item_ids"] != list(lookup):
        raise ValueError("Encoder checkpoint catalog differs from this catalog")
    if set(state["train_query_ids"]) != {row["query_id"] for row in train}:
        raise ValueError("Encoder checkpoint must be trained on the current split")
    docs = catalog_texts(catalog, state.get("document_mode", "metadata"))
    weighted = state["tfidf"].transform(state["vectorizer"].transform(docs)).tocsr()
    print(f"Loaded supervised encoder: {path}", flush=True)
    return state, weighted


def retrieve_hard_ltr(catalog, train, target, lookup, args):
    from neural import encode, refine_ltr

    if args.encoder is None:
        docs = catalog_texts(catalog, args.document_mode)
        state, documents = fit_encoder(docs, train, lookup, args, supervised=True)
    else:
        state, documents = load_encoder(args.encoder, catalog, train, lookup)
    vec, tf = state["vectorizer"], state["tfidf"]

    def transform(texts):
        return tf.transform(vec.transform(texts)).astype(np.float32).tocsr()

    # Cycle which two reviews are omitted without ever altering the labels.
    partial = [transform([" ".join(words(r) for j, r in enumerate(row["reviews"])
        if j not in (skip, (skip + 2) % 5)) for row in train]) for skip in range(3)]
    gold = np.array([lookup[str(r["item_id"])] for r in train])
    model, history = refine_ltr(state["model"], transform(queries(train)), partial,
        documents, gold, args.refine_epochs, args.batch_size, args.learning_rate / 2)
    state.update(model=model, refine_loss=history)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(state, args.out / f"{args.action}_hard_ltr_model.joblib")
    q = encode(model, transform(queries(target)))
    d = encode(model, documents)
    return np.vstack([top(q[i:i + 128] @ d.T) for i in range(0, len(q), 128)])


def retrieve(catalog, train, target, method, lookup, args=None):
    if method in ("hybrid", "rerank"):
        from hybrid import retrieve_hybrid
        return retrieve_hybrid(catalog, train, target, lookup, args)
    if method == "hard_ltr":
        return retrieve_hard_ltr(catalog, train, target, lookup, args)
    docs = catalog_texts(catalog, args.document_mode)
    vec = CountVectorizer(dtype=np.float32, token_pattern=r"(?u)\b\w+\b", max_features=40000)
    counts = vec.fit_transform(docs)
    texts = queries(target)
    if method == "bm25":
        index = bm25_index(counts)
        def score(batch):
            return (vec.transform(batch) @ index).toarray()
    elif method in ("lsa", "scale"):
        tf = TfidfTransformer(sublinear_tf=True)
        weighted = tf.fit_transform(counts)
        svd = TruncatedSVD(n_components=min(128, min(weighted.shape) - 1), random_state=42)
        vectors = normalize(svd.fit_transform(weighted))
        def encode(batch):
            return normalize(svd.transform(tf.transform(vec.transform(batch))))
        scale = 1
        if method == "scale":
            gold = np.array([lookup[str(r["item_id"])] for r in train])
            scale = learn_scale(encode(queries(train)), vectors, gold)
        def score(batch):
            return (encode(batch) * scale) @ vectors.T
    else:
        from neural import encode
        state, weighted = fit_encoder(docs, train, lookup, args, method == "ltr", vec, counts)
        tf, model = state["tfidf"], state["model"]
        vectors = encode(model, weighted)
        args.out.mkdir(parents=True, exist_ok=True)
        # Includes preprocessing and full encoder weights, not only a scoring head.
        joblib.dump(state, args.out / f"{args.action}_{method}_model.joblib")
        def score(batch):
            q = tf.transform(vec.transform(batch)).astype(np.float32).tocsr()
            return encode(model, q) @ vectors.T
    return np.vstack([top(score(texts[i:i+32])) for i in range(0, len(texts), 32)])


def submit(template, path, ids, predictions):
    if len(ids) != len(predictions) or len(set(ids)) != len(ids):
        raise ValueError("Prediction count or duplicate query IDs")
    if any(len(p) != 10 or len(set(p)) != 10 for p in predictions):
        raise ValueError("Each prediction must contain ten distinct product IDs")
    if template is None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            writer.writerows([qid, *pred] for qid, pred in zip(ids, predictions))
        return
    with template.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if len(rows) != len(ids) or len({r[0] for r in rows}) != len(rows) or {r[0] for r in rows} != set(ids):
        raise ValueError("Template query IDs differ from test_queries.json")
    by_id = dict(zip(ids, predictions))
    output = []
    for row in rows:
        pred = list(by_id[row[0]])
        if len(header) == 11:
            fields = pred
        elif len(header) == 2:
            sample = row[1].strip()
            if sample.startswith("["):
                fields = [json.dumps(pred)]
            else:
                sep = next((s for s in [", ", ",", ";", "|", " "] if len(sample.split(s)) == 10), None)
                if sep is None:
                    raise ValueError("Unknown dummy CSV format. Inspect the official random predictions.")
                fields = [sep.join(pred)]
        else:
            raise ValueError("Unsupported template columns")
        output.append([row[0], *fields])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["validate", "predict"])
    root = Path(__file__).resolve().parent
    p.add_argument("--method", choices=["bm25", "dense", "ltr", "lsa", "scale", "hybrid", "rerank", "hard_ltr"], default="bm25")
    p.add_argument("--data", type=Path, default=root / "data")
    p.add_argument("--out", type=Path, default=root / "outputs")
    p.add_argument("--cache", type=Path, default=root / "cache")
    p.add_argument("--dimensions", type=int, default=96)
    p.add_argument("--dense-epochs", type=int, default=2)
    p.add_argument("--ltr-epochs", type=int, default=3)
    p.add_argument("--refine-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--template", type=Path)
    p.add_argument("--encoder", type=Path, help="Trusted local LTR checkpoint for hybrid, rerank, or hard_ltr")
    p.add_argument("--extra-encoder", type=Path, help="Second trusted LTR checkpoint for hybrid fusion")
    p.add_argument("--document-mode", choices=["metadata", "title"], default="metadata")
    p.add_argument("--reverse-weight", type=float, default=0.0,
        help="Target-query neighborhood penalty for hybrid/rerank; default disables it")
    p.add_argument("--mutual-weight", type=float, default=0.0,
        help="Weight for reciprocal product-to-query retrieval in hybrid fusion")
    p.add_argument("--dense-candidates", type=int, default=100, help="Dense shortlist size for hybrid/rerank")
    p.add_argument("--late-interaction", action="store_true", help="Add token-level MaxSim features to rerank")
    p.add_argument("--ranking-model", type=Path, help="Reuse a trusted local reranker checkpoint")
    p.add_argument("--score-dump", type=Path, help="Save all shortlist scores for offline ranking experiments")
    p.add_argument("--student-id")
    a = p.parse_args()
    if a.encoder and a.method not in ("hybrid", "rerank", "hard_ltr"):
        p.error("--encoder is only supported by hybrid, rerank, and hard_ltr")
    if a.extra_encoder and a.method != "hybrid":
        p.error("--extra-encoder is only supported by hybrid")
    if a.late_interaction and a.method != "rerank":
        p.error("--late-interaction is only supported by rerank")
    if a.ranking_model and a.method != "rerank":
        p.error("--ranking-model is only supported by rerank")
    if a.score_dump and a.method not in ("hybrid", "rerank"):
        p.error("--score-dump is only supported by hybrid and rerank")
    if not 0 <= a.mutual_weight <= 1 or (a.mutual_weight and a.method != "hybrid"):
        p.error("mutual-weight must be between 0 and 1 and is only supported by hybrid")
    if not 0 <= a.reverse_weight <= 1 or a.dense_candidates < 10:
        p.error("reverse-weight must be between 0 and 1 and dense-candidates must be at least 10")
    if min(a.dimensions, a.dense_epochs, a.ltr_epochs, a.refine_epochs, a.threads) < 1 or a.batch_size < 2 or a.learning_rate <= 0:
        p.error("Positive dimensions/epochs/threads/lr and batch-size >= 2 required")
    if a.student_id and (Path(a.student_id).name != a.student_id or any(c in a.student_id for c in '/\\:')):
        p.error("student-id must not contain path separators")
    started = time.perf_counter()
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=a.threads)
    cat = records(a.data / "catalog.json")
    train = records(a.data / "train_gold.json")
    items = np.array([str(r["item_id"]) for r in cat])
    lookup = {v: i for i, v in enumerate(items)}
    if len(lookup) < 10 or len(lookup) != len(cat):
        raise ValueError("Need at least ten unique products and no duplicate IDs")
    if a.action == "validate":
        groups = [str(r["item_id"]) for r in train]
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(train, groups=groups))
        target = [train[i] for i in va]
        train = [train[i] for i in tr]
    else:
        target = records(a.data / "test_queries.json")
    ids = [str(r["query_id"]) for r in target]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate query IDs")
    print(f"{a.action} {a.method}: catalog={len(cat)}, train={len(train)}, target={len(target)}", flush=True)
    pred = items[retrieve(cat, train, target, a.method, lookup, a)]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.action == "validate":
        gold = np.array([str(r["item_id"]) for r in target])
        hits = (pred == gold[:, None]).any(axis=1)
        print(f"{a.method} Recall@10 = {hits.mean():.6f} ({hits.sum()}/{len(hits)})")
        with (a.out / f"validation_{a.method}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "gold", "hit", "top10"])
            w.writerows(zip(ids, gold, hits, map(" ".join, pred)))
    else:
        path = a.out / (f"{a.student_id}_final.csv" if a.student_id else f"predictions_{a.method}.csv")
        submit(a.template, path, ids, pred)
        print(path)
    metrics = {"action": a.action, "method": a.method, "catalog_size": len(cat),
        "training_size": len(train), "target_size": len(target), "seed": 42,
        "seconds": round(time.perf_counter() - started, 3),
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": torch.__version__, "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "kaggle_recall_at_10": None}
    if a.action == "validate":
        metrics.update(recall_at_10=float(hits.mean()), hits=int(hits.sum()),
            validation_query_ids=ids)
    (a.out / f"{a.action}_{a.method}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
