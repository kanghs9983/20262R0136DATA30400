"""CPU full-catalog retrieval on the original product-grouped validation split."""

import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from attribute_ranker import normalize
from main import bm25_index, catalog_texts, queries, records, top, words

OUT = Path("outputs/v31_lexical_residual")
DATA = Path("data")
FIELDS = ("title", "store", "features", "description")
WIDTH = 300
TOKEN = r"(?u)\b\w+(?:[-./]\w+)*\b"


def validation():
    labeled = records(DATA / "train_gold.json")
    fit, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(
        labeled, groups=[row["item_id"] for row in labeled]))
    catalog = records(DATA / "catalog.json")
    catalog_ids = np.array([row["item_id"] for row in catalog])
    rows = [labeled[i] for i in held]
    qids = np.array([row["query_id"] for row in rows])
    with np.load("outputs/v04/valid_features.npz") as saved:
        if not np.array_equal(qids, saved["query_ids"]) or not np.array_equal(catalog_ids, saved["item_ids"]):
            raise ValueError("Retrieval inputs differ from the existing validation cache")
    return catalog, catalog_ids, [labeled[i] for i in fit], rows, qids


def cached(names, qids, id_key):
    for name in names:
        path = OUT / f"{name}.npz"
        if not path.exists():
            return False
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["qids"], qids) or saved["catalog_key"].item() != id_key:
                raise ValueError(f"Review split or catalog changed for {path}")
    return True


def save(name, qids, id_key, ranking, scores, elapsed, **extra):
    path = OUT / f"{name}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, qids=qids, catalog_key=id_key, rank=ranking, scores=scores,
                            seconds=elapsed, **extra)
    path.with_suffix(".tmp").replace(path)
    print("Saved", name, round(elapsed, 1), "s", flush=True)


def evaluate_scores(names, score_batch, batch_size, qids, id_key, started):
    ranks = {name: np.empty((len(qids), WIDTH), np.int32) for name in names}
    scores = {name: np.empty((len(qids), WIDTH), np.float32) for name in names}
    for begin in range(0, len(qids), batch_size):
        batch = slice(begin, min(begin+batch_size, len(qids)))
        values = score_batch(batch)
        for name in names:
            candidates = top(values[name], WIDTH)
            ranks[name][batch] = candidates
            scores[name][batch] = np.take_along_axis(values[name], candidates, axis=1)
        if batch.stop % 800 == 0:
            print(names[0], batch.stop, "/", len(qids), flush=True)
    elapsed = time.perf_counter()-started
    for name in names:
        save(name, qids, id_key, ranks[name], scores[name], elapsed)


def scaled(scores):
    return scores/np.maximum(scores.max(1, keepdims=True), 1e-8)


def prune(matrix, limit, weights=None):
    matrix = matrix.tocsr(copy=True)
    for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        if b-a > limit:
            values = matrix.data[a:b]
            priority = values if weights is None else values*weights[matrix.indices[a:b]]
            values[np.argpartition(priority, -limit)[:-limit]] = 0
    matrix.eliminate_zeros()
    return matrix


def bm25_views(catalog, reviews, joined, qids, id_key, requested=None):
    names = (*FIELDS, "bm25_fields", "rare_exact", "bm25_review_max", "bm25_review_top2",
             "bm25_review_top3", "bm25_review_mean", "bm25_review_weighted", "bm25_review_rrf")
    names = tuple(name for name in names if requested is None or name in requested)
    if not names or cached(names, qids, id_key):
        return
    started = time.perf_counter()
    fields = [[words(row.get(field)) for row in catalog] for field in FIELDS]
    vocabulary = CountVectorizer(dtype=np.float32, token_pattern=TOKEN, min_df=2, max_df=.18,
                                 max_features=100000)
    documents = vocabulary.fit_transform(catalog_texts(catalog))
    document_frequency = np.bincount(documents.indices, minlength=len(vocabulary.vocabulary_))
    term_weight = np.log1p(len(catalog)/(1+document_frequency))
    del documents
    indexes = [bm25_index(vocabulary.transform(texts)) for texts in fields]
    title = vocabulary.transform(fields[0])
    df = np.bincount(title.indices, minlength=len(vocabulary.vocabulary_))
    rare_weight = np.where((df >= 1) & (df <= 75), np.log1p(len(title.indptr)/(1+df))**2, 0)
    rare_index = title.sign().multiply(rare_weight.astype(np.float32)).T.tocsr()
    full_queries = prune(vocabulary.transform(joined), 160, term_weight)
    review_queries = prune(vocabulary.transform(reviews), 64, term_weight)
    weights = (.55, .10, .22, .13)

    def score_batch(batch):
        counts = full_queries[batch]
        result = {name: (counts @ idx).toarray() for name, idx in zip(FIELDS, indexes)}
        result["bm25_fields"] = sum(w*scaled(result[name]) for w, name in zip(weights, FIELDS))
        result["rare_exact"] = (counts.sign() @ rare_index).toarray()
        view_counts = review_queries[batch.start*5:batch.stop*5]
        views = sum(w*scaled((view_counts @ idx).toarray()) for w, idx in zip(weights, indexes))
        result.update(review_scores(views, "bm25"))
        return result

    evaluate_scores(names, score_batch, 16, qids, id_key, started)


def review_scores(views, prefix):
    cube = views.reshape(-1, 5, views.shape[-1])
    ordered = np.sort(cube, axis=1)
    # Weight views by the margin between their first and tenth candidates.
    best = np.partition(cube, -10, axis=2)[..., -10:]
    confidence = (best.max(2)-best.min(2))+.02
    weights = confidence/confidence.sum(1, keepdims=True)
    rank = top(views, WIDTH).reshape(len(cube), 5, WIDTH)
    rr = np.arange(len(cube))[:, None, None]
    positive = cube[rr, np.arange(5)[None, :, None], rank] > 0
    rrf = np.zeros_like(cube[:, 0])
    np.add.at(rrf, (np.broadcast_to(rr, rank.shape), rank),
              positive/(30+np.arange(1, WIDTH+1)))
    return {f"{prefix}_review_max": ordered[:, -1],
            f"{prefix}_review_top2": ordered[:, -2:].mean(1),
            f"{prefix}_review_top3": ordered[:, -3:].mean(1),
            f"{prefix}_review_mean": cube.mean(1),
            f"{prefix}_review_weighted": np.einsum("qr,qrd->qd", weights, cube),
            f"{prefix}_review_rrf": rrf}


def lexical(catalog, reviews, joined, qids, id_key, requested=None):
    names = ("bm25_original",)
    if (requested is None or "bm25_original" in requested) and not cached(names, qids, id_key):
        started = time.perf_counter()
        vectorizer = CountVectorizer(dtype=np.float32, token_pattern=r"(?u)\b\w+\b", max_features=40000)
        index = bm25_index(vectorizer.fit_transform(catalog_texts(catalog)))
        query = vectorizer.transform(joined)
        evaluate_scores(names, lambda batch: {"bm25_original": (query[batch] @ index).toarray()},
                        32, qids, id_key, started)
    bm25_views(catalog, reviews, joined, qids, id_key, requested)
    variants = (("char_35", "char", (3, 5), False), ("char_24", "char", (2, 4), False),
                ("char_wb_34", "char_wb", (3, 4), False),
                ("char_wb_normalized", "char_wb", (3, 4), True),
                ("word_12", "word", (1, 2), True))
    for name, analyzer, grams, normalized in variants:
        names = (name,)
        if name == "char_wb_34":
            names += tuple(f"char_review_{stat}" for stat in ("max", "top2", "top3", "mean", "weighted", "rrf"))
        names = tuple(source for source in names if requested is None or source in requested)
        if not names or cached(names, qids, id_key):
            continue
        started = time.perf_counter()
        titles = [words(row["title"]) for row in catalog]
        vectorizer = TfidfVectorizer(dtype=np.float32, analyzer=analyzer, ngram_range=grams,
                                    token_pattern=TOKEN, min_df=2, max_df=.28, sublinear_tf=True,
                                    max_features=150000, strip_accents="unicode" if normalized else None)
        index = vectorizer.fit_transform([normalize(t) for t in titles] if normalized else titles).T.tocsr()
        query = prune(vectorizer.transform([normalize(t) for t in joined] if normalized else joined), 240)
        per_review = prune(vectorizer.transform(reviews), 120) if any(s.startswith("char_review_") for s in names) else None

        def score_batch(batch):
            result = {name: (query[batch] @ index).toarray()}
            if per_review is not None:
                result.update(review_scores((per_review[batch.start*5:batch.stop*5] @ index).toarray(), "char"))
            return result

        evaluate_scores(names, score_batch, 16, qids, id_key, started)


def dense_views(catalog, ids, fit, reviews, joined, qids, id_key, requested=None):
    import torch
    from threadpoolctl import threadpool_limits

    from hybrid import dense_vectors
    from main import load_encoder
    from neural import encode

    names = ("ltr_original", *(f"ltr_review_{stat}" for stat in ("max", "top2", "top3", "mean", "weighted", "rrf")))
    names = tuple(name for name in names if requested is None or name in requested)
    if not names or cached(names, qids, id_key):
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        state, matrix = load_encoder(Path("outputs/validate_ltr_model.joblib"), catalog, fit,
                                     {item: i for i, item in enumerate(ids)})
        docs = encode(state["model"], matrix)
        query = dense_vectors(state, joined)
        views = dense_vectors(state, reviews)

        def score_batch(batch):
            result = {"ltr_original": query[batch] @ docs.T}
            per_review = views[batch.start*5:batch.stop*5] @ docs.T
            if set(names) <= {"ltr_original", "ltr_review_top2"}:
                if "ltr_review_top2" in names:
                    cube = per_review.reshape(-1, 5, per_review.shape[-1])
                    result["ltr_review_top2"] = np.partition(cube, -2, axis=1)[:, -2:].mean(1)
            else:
                result.update(review_scores(per_review, "ltr"))
            return result

        evaluate_scores(names, score_batch, 16, qids, id_key, started)


def main():
    import hashlib

    OUT.mkdir(parents=True, exist_ok=True)
    catalog, ids, fit, validation_rows, qids = validation()
    id_key = hashlib.sha256(ids.tobytes()).hexdigest()
    reviews = [words(r) for row in validation_rows for r in row["reviews"]]
    joined = queries(validation_rows)
    lexical(catalog, reviews, joined, qids, id_key)
    dense_views(catalog, ids, fit, reviews, joined, qids, id_key)


if __name__ == "__main__":
    main()
