"""Fit sparse IBM Model 1 in four product folds and test a frozen lexical exchange."""

import time

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from lexical_matching_eval import AUDIT as OUT, benchmark, evaluate
from lexical_residual import TOKEN, validation
from main import queries, words
from product_language import associate, prune_rows


def padded_terms(matrix, width):
    padded = np.full((matrix.shape[0], width), -1, np.int32)
    for row, (start, stop) in enumerate(zip(matrix.indptr[:-1], matrix.indptr[1:])):
        padded[row, :stop-start] = matrix.indices[start:stop]
    return padded


def binary(matrix):
    matrix.data.fill(1)
    return matrix


def inputs(qids):
    cache = OUT / "inputs.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if not np.array_equal(qids, saved["qids"]):
                raise ValueError("Translation cache uses another validation split")
            paired, n_fit = saved["paired"], int(saved["n_fit"])
        return paired, n_fit, *(load_npz(OUT / f"{name}.npz") for name in ("review", "view", "title", "body"))
    catalog, catalog_ids, fit, held, observed = validation()
    if not np.array_equal(qids, observed):
        raise ValueError("Translation cache uses another validation split")
    fit_product = {row["item_id"] for row in fit}
    if fit_product.intersection(row["item_id"] for row in held):
        raise ValueError("Translation vocabulary split shares products")
    lookup = {item: i for i, item in enumerate(catalog_ids)}
    paired = np.asarray([lookup[row["item_id"]] for row in fit + held])
    train_text = queries(fit)
    title_text = [words(row["title"]) for row in catalog]
    common = dict(ngram_range=(1, 2), token_pattern=TOKEN, strip_accents="unicode", dtype=np.float32)
    query_vectorizer = CountVectorizer(**common, min_df=4, max_df=.32, max_features=20000)
    title_vectorizer = CountVectorizer(**common, min_df=2, max_df=.35, max_features=22000)
    learn = query_vectorizer.fit_transform(train_text)
    review = query_vectorizer.transform(train_text + queries(held))
    view = query_vectorizer.transform(words(r) for row in held for r in row["reviews"])
    title = title_vectorizer.fit_transform(title_text)
    body = title_vectorizer.transform(" ".join((title_word, words(row.get("features"))[:500],
                                                words(row.get("description"))[:450]))
                                      for title_word, row in zip(title_text, catalog, strict=True))
    review_idf = np.log1p(len(fit) / (1 + np.bincount(learn.indices, minlength=learn.shape[1])))
    title_idf = np.log1p(len(title_text) / (1 + np.bincount(title.indices, minlength=title.shape[1])))
    # Keep document frequency and term frequency in the pruning priority. Fit alignment on presence.
    matrices = []
    for name, matrix, width, idf in (("review", review, 42, review_idf), ("view", view, 38, review_idf),
                                      ("title", title, 24, title_idf), ("body", body, 48, title_idf)):
        matrix = binary(prune_rows(matrix.multiply(idf.astype(np.float32)).tocsr(), width))
        matrix.sort_indices()
        save_npz(OUT / f"{name}.npz", matrix)
        matrices.append(matrix)
    np.savez_compressed(cache, qids=qids, paired=paired, n_fit=len(fit))
    return paired, len(fit), *matrices


def background(counts):
    count = np.asarray(counts.sum(0)).ravel() + .5
    return (count / count.sum()).astype(np.float32)


def alignment_plan(review, title, keys):
    r = padded_terms(review, 42)
    t = padded_terms(title, 24)
    edge, review_token, title_token = [], [], []
    for first in range(0, len(r), 256):
        left, right = r[first:first+256], t[first:first+256]
        q, a, b = np.nonzero((left[:, :, None] >= 0) & (right[:, None, :] >= 0))
        pairs = left[q, a].astype(np.int64)*title.shape[1] + right[q, b]
        at = np.searchsorted(keys, pairs).clip(max=len(keys)-1)
        present = keys[at] == pairs
        edge.append(at[present].astype(np.int32))
        review_token.append(((q[present]+first)*42+a[present]).astype(np.int32))
        title_token.append(((q[present]+first)*24+b[present]).astype(np.int32))
    return np.concatenate(edge), np.concatenate(review_token), np.concatenate(title_token), r, t


def em(initial, edge, source, observed, background_mass):
    support = np.bincount(source, weights=initial, minlength=int(source.max())+1)
    probabilities = initial / support[source]
    prior = probabilities.copy()
    for _ in range(2):
        weight = probabilities[edge]
        total = np.bincount(observed, weights=weight, minlength=len(background_mass)) + background_mass
        updated = np.bincount(edge, weights=weight/total[observed], minlength=len(initial)) + .35*prior
        normalizer = np.bincount(source, weights=updated, minlength=len(support))
        probabilities = updated / normalizer[source]
    return probabilities.astype(np.float32)


def fit_translation(review, title):
    # Reuse the legacy smoothed PPMI as initialization. The new estimates allocate each
    # observed term's credit to its competing source terms within that training product.
    pmi = associate(review, title)
    forward = prune_rows(pmi, 48)
    reverse = prune_rows(pmi.T, 64).T
    support = forward.maximum(reverse).tocsr()
    support.sort_indices()
    r, t = support.nonzero()
    keys = r.astype(np.int64)*title.shape[1] + t
    edge, observed_r, observed_t, review_words, title_words = alignment_plan(review, title, keys)
    p_review, p_title = background(review), background(title)
    # The null/background channel consumes probability mass from generic terms.
    bg_r = (.30/.70*p_review[review_words.clip(min=0)] * (title_words >= 0).sum(1, keepdims=True))
    bg_t = (.30/.70*p_title[title_words.clip(min=0)] * (review_words >= 0).sum(1, keepdims=True))
    fwd = em(support.data, edge, r, observed_t, bg_t.ravel())
    rev = em(support.data, edge, t, observed_r, bg_r.ravel())
    return (csr_matrix((fwd, support.indices, support.indptr), shape=support.shape),
            csr_matrix((rev, (t, r)), shape=support.shape[::-1]), p_title, p_review)


def likelihood_projection(source, model, background_probability, mix=.7):
    prediction = (normalize(source, norm="l1") @ model).tocsr()
    prediction.data = np.log1p((mix/(1-mix))*prediction.data / background_probability[prediction.indices])
    return prediction


def score_titles(prediction, title, pool):
    count = prediction.shape[0] // len(pool)
    values = np.empty((len(pool), count, pool.shape[1]), np.float32)
    for q, candidates in enumerate(pool):
        observed = title[candidates]
        selected = prediction[q*count:(q+1)*count]
        values[q] = (selected @ observed.T).toarray()
    return values


def main():
    gold, qids, data = benchmark()
    pool = data["retained"]
    folds = list(GroupKFold(4).split(gold, groups=gold))
    paired, n_fit, review, views, title, _ = inputs(qids)
    if not np.array_equal(paired[n_fit:], gold):
        raise ValueError("Translation training and ranking labels disagree")
    title_l1 = normalize(title, norm="l1")
    result = {key: np.empty(pool.shape, np.float32) for key in ("v38_ibm1_title", "v38_ibm1_review_top2")}
    training_seconds = inference_seconds = 0.
    for fold, (fit, held) in enumerate(folds):
        rows = np.r_[np.arange(n_fit), n_fit+fit]
        if np.intersect1d(paired[rows], gold[held]).size:
            raise ValueError("Held products appear in translation training")
        prefix = OUT / f"fold{fold}"
        cache = prefix.with_suffix(".npz")
        if cache.exists():
            with np.load(cache) as saved:
                if not np.array_equal(held, saved["held"]) or not np.array_equal(rows, saved["fit"]):
                    raise ValueError("Saved translation parameters use another fold")
                p_title, elapsed = saved["p_title"], float(saved["train_seconds"])
            forward = load_npz(prefix.with_suffix(".forward.npz"))
        else:
            started = time.perf_counter()
            forward, reverse, p_title, p_review = fit_translation(review[rows], title[paired[rows]])
            elapsed = time.perf_counter()-started
            save_npz(prefix.with_suffix(".forward.npz"), forward)
            save_npz(prefix.with_suffix(".reverse.npz"), reverse)
            np.savez_compressed(cache, held=held, fit=rows, p_title=p_title, p_review=p_review, train_seconds=elapsed)
        training_seconds += elapsed
        started = time.perf_counter()
        query = likelihood_projection(review[n_fit+held], forward, p_title)
        one = likelihood_projection(views[(held[:, None]*5+np.arange(5)).ravel()], forward, p_title)
        result["v38_ibm1_title"][held] = score_titles(query, title_l1, pool[held])[:, 0]
        per_review = score_titles(one, title_l1, pool[held])
        result["v38_ibm1_review_top2"][held] = np.partition(per_review, -2, axis=1)[:, -2:].mean(1)
        inference_seconds += time.perf_counter()-started
        print("v38 held fold", fold+1, "fit seconds", round(elapsed, 1), flush=True)
    np.savez_compressed(OUT / "scores.npz", qids=qids, pool=pool, **result)
    evaluate(OUT, result, "python -B lexical_translation.py", folds,
             dict(train_seconds=training_seconds, inference_seconds=inference_seconds, gpu_peak_allocated_mib=0.))


if __name__ == "__main__":
    main()
