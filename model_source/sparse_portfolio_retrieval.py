"""Score the portfolio's required sparse sources without sorting dense review cubes."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from attribute_ranker import normalize
from lexical_residual import FIELDS, TOKEN, WIDTH, cached, prune, save
from main import bm25_index, catalog_texts, top, words


def sparse_top(matrix, k):
    matrix = matrix.tocsr(copy=True)
    matrix.eliminate_zeros()
    n, width = matrix.shape
    cols = np.empty((n, k), np.int32)
    scores = np.zeros((n, k), np.float32)
    prefix = np.arange(min(width, k*2), dtype=np.int32)
    for q, (lo, hi) in enumerate(zip(matrix.indptr[:-1], matrix.indptr[1:])):
        data, items = matrix.data[lo:hi], matrix.indices[lo:hi]
        if len(data) > k:
            boundary = np.partition(data, len(data)-k)[-k]
            above = np.flatnonzero(data > boundary)
            ties = np.flatnonzero(data == boundary)
            keep = k-len(above)
            if len(ties) > keep:
                ties = ties[np.argpartition(items[ties], keep-1)[:keep]]
            use = np.r_[above, ties]
            data, items = data[use], items[use]
        ranked = np.lexsort((items, -data))
        cols[q, :len(items)], scores[q, :len(items)] = items[ranked], data[ranked]
        if len(items) < k:
            cols[q, len(items):] = prefix[~np.isin(prefix, items)][:k-len(items)]
    return cols, scores


def scale(matrix):
    maximum = matrix.max(axis=1).toarray().ravel().clip(min=1e-8)
    result = matrix.tocsr(copy=True)
    result.data /= np.repeat(maximum, np.diff(result.indptr))
    return result


def evaluate(names, scorer, queries, id_key, start, batch_size=32):
    result = {n: (np.empty((len(queries), WIDTH), np.int32), np.empty((len(queries), WIDTH), np.float32)) for n in names}
    batches = [slice(lo, min(lo+batch_size, len(queries))) for lo in range(0, len(queries), batch_size)]

    def select(batch):
        resolved = {}
        for name, matrix in scorer(batch).items():
            if name not in result:
                continue
            if isinstance(matrix, np.ndarray):
                ranked = top(matrix, WIDTH)
                scores = np.take_along_axis(matrix, ranked, axis=1)
            else:
                ranked, scores = sparse_top(matrix, WIDTH)
            resolved[name] = ranked, scores
        return resolved

    with ThreadPoolExecutor(max_workers=6 if len(queries) > 1000 else 1) as workers:
        for batch, resolved in zip(batches, workers.map(select, batches), strict=True):
            for name, (ranked, scores) in resolved.items():
                result[name][0][batch], result[name][1][batch] = ranked, scores
            if batch.stop % 1600 < batch_size or batch.stop == len(queries):
                print(names[0], batch.stop, "/", len(queries), flush=True)
    for name, (rank, scores) in result.items():
        save(name, queries, id_key, rank, scores, time.perf_counter()-start)


def bm25(catalog, reviews, joined, qids, key, requested):
    names = tuple(n for n in (*FIELDS, "bm25_fields", "rare_exact", "bm25_review_rrf") if n in requested)
    if not names or cached(names, qids, key):
        return
    start = time.perf_counter()
    fields = [[words(row.get(field)) for row in catalog] for field in FIELDS]
    vec = CountVectorizer(dtype=np.float32, token_pattern=TOKEN, min_df=2, max_df=.18, max_features=100000)
    documents = vec.fit_transform(catalog_texts(catalog))
    df = np.bincount(documents.indices, minlength=len(vec.vocabulary_))
    del documents
    term_weight = np.log1p(len(catalog)/(1+df))
    index = [bm25_index(vec.transform(texts)) for texts in fields]
    title = vec.transform(fields[0])
    title_df = np.bincount(title.indices, minlength=len(vec.vocabulary_))
    rare = np.where((title_df >= 1) & (title_df <= 75), np.log1p(len(title.indptr)/(1+title_df))**2, 0)
    rare_index = title.sign().multiply(rare.astype(np.float32)).T.tocsr()
    combined = prune(vec.transform(joined), 160, term_weight)
    per_review = prune(vec.transform(reviews), 64, term_weight)
    weights = (.55, .10, .22, .13)

    def score(batch):
        joined = combined[batch]
        result = {name: (joined @ x).tocsr() for name, x in zip(FIELDS, index, strict=True)}
        result["bm25_fields"] = sum(w*scale(result[name]) for w, name in zip(weights, FIELDS, strict=True))
        result["rare_exact"] = joined.sign() @ rare_index
        view_counts = per_review[batch.start*5:batch.stop*5]
        views = sum(w*scale(view_counts @ x) for w, x in zip(weights, index, strict=True))
        ranks, values = sparse_top(views, WIDTH)
        q = np.repeat(np.arange(batch.stop-batch.start), 5)[:, None]
        rrf = np.zeros((len(q)//5, len(catalog)), np.float32)
        np.add.at(rrf, (np.broadcast_to(q, ranks.shape), ranks), (values > 0)/(30+np.arange(1, WIDTH+1)))
        result["bm25_review_rrf"] = rrf
        return result

    evaluate(names, score, qids, key, start, batch_size=24)


def lexical(catalog, reviews, joined, qids, key, requested):
    bm25(catalog, reviews, joined, qids, key, requested)
    variants = (("char_wb_34", "char_wb", (3, 4), False), ("word_12", "word", (1, 2), True))
    for name, analyzer, grams, normalized in variants:
        targets = (name, "char_review_max", "char_review_weighted") if not normalized else (name,)
        names = tuple(x for x in targets if x in requested)
        if not names or cached(names, qids, key):
            continue
        start = time.perf_counter()
        titles = [words(row["title"]) for row in catalog]
        vec = TfidfVectorizer(dtype=np.float32, analyzer=analyzer, ngram_range=grams, token_pattern=TOKEN,
                              min_df=2, max_df=.28, sublinear_tf=True, max_features=150000,
                              strip_accents="unicode" if normalized else None)
        index = vec.fit_transform([normalize(t) for t in titles] if normalized else titles).T.tocsr()
        query = prune(vec.transform([normalize(t) for t in joined] if normalized else joined), 240)
        per_review = None if normalized else prune(vec.transform(reviews), 120)

        def score(batch):
            result = {name: query[batch] @ index}
            if per_review is None:
                return result
            views = (per_review[batch.start*5:batch.stop*5] @ index).tocsr()
            _, best = sparse_top(views, 10)
            margins = (best[:, 0]-best[:, -1]).reshape(-1, 5)+.02
            weights = margins/margins.sum(1, keepdims=True)
            maximum = views[::5]
            for i in range(1, 5):
                maximum = maximum.maximum(views[i::5])
            weighted = sum(views[i::5].multiply(weights[:, i, None]) for i in range(5))
            result.update(char_review_max=maximum, char_review_weighted=weighted)
            return result

        evaluate(names, score, qids, key, start)
