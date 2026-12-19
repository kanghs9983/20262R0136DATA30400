"""Learn review-to-catalog language associations from labeled product pairs."""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from main import queries, words


def prune_rows(matrix, width):
    matrix = matrix.tocsr()
    buffers = []
    terms = []
    indptr = [0]
    for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        values = matrix.data[a:b]
        if len(values) > width:
            selected = np.argpartition(values, -width)[-width:]
            values = values[selected]
            keys = matrix.indices[a:b][selected]
        else:
            keys = matrix.indices[a:b]
        buffers.append(values)
        terms.append(keys)
        indptr.append(indptr[-1] + len(keys))
    result = csr_matrix((np.concatenate(buffers), np.concatenate(terms), indptr), shape=matrix.shape)
    result.sort_indices()
    return result


def fitted_tfidf(texts, *, catalog=False):
    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2 if catalog else 3,
        max_df=.55, max_features=32000 if catalog else 42000, strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    raw = vectorizer.fit_transform(texts)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(raw)
    return vectorizer, raw, tfidf


def associate(review_counts, title_counts):
    left, right = review_counts.copy(), title_counts.copy()
    left.data.fill(1.)
    right.data.fill(1.)
    left_df = np.asarray(left.sum(axis=0)).ravel()
    right_df = np.asarray(right.sum(axis=0)).ravel()
    co = (left.T @ right).tocsr()
    co.data[co.data < 2.] = 0.
    co.eliminate_zeros()
    for start in range(0, co.shape[0], 512):
        stop = min(start + 512, co.shape[0])
        a, b = co.indptr[start], co.indptr[stop]
        counts = co.data[a:b]
        expected = np.repeat(left_df[start:stop] / left.shape[0], np.diff(co.indptr[start:stop + 1]))
        expected *= right_df[co.indices[a:b]]
        counts[:] = np.maximum(np.log((counts + .5) / (expected + .5)), 0.) * counts / (counts + 4.)
    co.eliminate_zeros()
    return co


def transformed(matrix, mapping, width):
    pieces = [prune_rows(matrix[start:start + 256] @ mapping, width)
        for start in range(0, matrix.shape[0], 256)]
    return normalize(vstack(pieces, format="csr"))


def whiten(x):
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = centered.T @ centered / len(x)
    values, vectors = np.linalg.eigh(covariance)
    inv = (vectors / np.sqrt(np.maximum(values, 0.) + max(float(values.mean()) * .15, 1e-6))) @ vectors.T
    return mean, centered @ inv, inv


def canonical_vectors(q_fit, d_fit, q_target, d_title, d_body):
    q_svd = TruncatedSVD(n_components=192, n_iter=4, random_state=42).fit(q_fit)
    d_svd = TruncatedSVD(n_components=192, n_iter=4, random_state=43).fit(d_title)
    qm, q, qw = whiten(q_svd.transform(q_fit))
    dm, d, dw = whiten(d_svd.transform(d_fit))
    u, s, vt = np.linalg.svd(q.T @ d / len(q), full_matrices=False)
    scale = np.sqrt(np.maximum(s[:128], 0.))
    qp = qw @ (u[:, :128] * scale)
    dp = dw @ (vt[:128].T * scale)
    q = normalize((q_svd.transform(q_target) - qm) @ qp).astype(np.float32)
    title = normalize((d_svd.transform(d_title) - dm) @ dp).astype(np.float32)
    body = normalize((d_svd.transform(d_body) - dm) @ dp).astype(np.float32)
    return q, title, body


def dot_sparse(a, b, q, d):
    return np.asarray(a[q].multiply(b[d]).sum(axis=1)).ravel()


def learned_features(catalog, train, target, lookup, items, ends, output):
    qids = [row["query_id"] for row in target]
    fit_ids = [row["query_id"] for row in train]
    if output.is_file():
        with np.load(output, allow_pickle=False) as data:
            if (data["query_ids"].tolist() != qids or data["fit_ids"].tolist() != fit_ids
                    or not np.array_equal(data["items"], items) or not np.array_equal(data["ends"], ends)):
                raise ValueError(f"Language feature cache {output} differs from the current candidate inputs")
            return data["features"]

    title = [words(row["title"]) for row in catalog]
    body = [" ".join((words(row["title"]), words(row["features"])[:1200],
        words(row["description"])[:800])) for row in catalog]
    gold = np.array([lookup[row["item_id"]] for row in train])
    qv, train_review, qt = fitted_tfidf(queries(train))
    dv, title_counts, dt = fitted_tfidf(title, catalog=True)
    matched_titles = title_counts[gold]
    print(f"Learning language associations from {len(train):,} labeled pairs", flush=True)
    association = associate(train_review, matched_titles)
    forward = normalize(prune_rows(association, 48))
    reverse = normalize(prune_rows(association.T, 48))
    del association

    q_fit = qt.transform(train_review)
    q = qt.transform(qv.transform(queries(target)))
    title = dt.transform(title_counts)
    body = dt.transform(dv.transform(body))
    title_guess = transformed(q, forward, 128)
    review_guess = transformed(title, reverse, 160)
    body_guess = transformed(body, reverse, 160)
    print("Learned review-to-title and title-to-review features", flush=True)
    q_latent, title_latent, body_latent = canonical_vectors(q_fit, title[gold], q, title, body)
    print("Learned canonical review and catalog vectors", flush=True)

    result = np.empty((len(items), 8), dtype=np.float32)
    for start in range(0, len(target), 32):
        stop = min(start + 32, len(target))
        a, b = ends[start], ends[stop]
        rows = np.repeat(np.arange(start, stop), np.diff(ends[start:stop + 1]))
        docs = items[a:b]
        f1 = dot_sparse(title_guess, title, rows, docs)
        f2 = dot_sparse(title_guess, body, rows, docs)
        r1 = dot_sparse(q, review_guess, rows, docs)
        r2 = dot_sparse(q, body_guess, rows, docs)
        c1 = np.einsum("ij,ij->i", q_latent[rows], title_latent[docs])
        c2 = np.einsum("ij,ij->i", q_latent[rows], body_latent[docs])
        result[a:b] = np.column_stack([f1, f2, r1, r2, c1, c2, np.maximum(f1, r1), np.minimum(f1, r1)])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite language features")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez(temporary, features=result, items=items, ends=ends, query_ids=qids, fit_ids=fit_ids)
    temporary.replace(output)
    print(f"Saved {len(result):,} candidate pairs with learned language features", flush=True)
    return result
