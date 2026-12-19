"""Learn product embeddings from agreement between fields of the supplied catalog."""

import hashlib

import numpy as np
import torch
from scipy.special import softmax
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from torch.nn import functional as F

from main import words
from review_retrieval import ReviewEncoder, embed


def catalog_text(catalog):
    for row in catalog:
        title = words(row["title"])
        yield (title, words(row["store"]), words(row["features"])[:1400], words(row["description"])[:1000])


def drop_terms(matrix, rng, rate):
    matrix.data *= rng.random(matrix.nnz) >= rate
    matrix.eliminate_zeros()
    return matrix


def fit_catalog(model, titles, details, descriptions, device):
    rng = np.random.default_rng(613)
    sparse = torch.optim.SparseAdam(model.dictionary.parameters(), lr=.006)
    dense = torch.optim.AdamW([*model.reviews.parameters(), *model.products.parameters()], lr=.0015)
    has_description = np.diff(descriptions.indptr) > 0
    for epoch in range(3):
        order = rng.permutation(titles.shape[0])
        losses = []
        for first in range(0, len(order), 256):
            rows = order[first:first + 256]
            use_description = has_description[rows] & (rng.random(len(rows)) < .45)
            metadata = details[rows].multiply((~use_description)[:, None])
            metadata += descriptions[rows].multiply(use_description[:, None])
            query = drop_terms(metadata.tocsr(), rng, .16)
            product = drop_terms(titles[rows], rng, .08)
            q = model(query, document=False)
            d = model(product, document=True)
            score = q @ d.T / .07
            positive = torch.arange(len(rows), device=device)
            loss = (F.cross_entropy(score, positive) + F.cross_entropy(score.T, positive)) / 2
            sparse.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            loss.backward()
            sparse.step()
            dense.step()
            losses.append(float(loss.detach()))
        print(f"Catalog pretraining {epoch + 1}/3: contrastive loss {np.mean(losses):.4f}", flush=True)


def prepare_catalog(catalog, checkpoint):
    fields = list(catalog_text(catalog))
    fingerprint = hashlib.sha256()
    for row, parts in zip(catalog, fields):
        for value in (row["item_id"], *parts):
            fingerprint.update(value.encode("utf-8"))
            fingerprint.update(b"\x00")
    key = fingerprint.hexdigest()
    vectorizer = HashingVectorizer(n_features=2 ** 17, ngram_range=(1, 2), alternate_sign=False,
        norm=None, dtype=np.float32, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    title = vectorizer.transform(f"{text} {brand}" for text, brand, _, _ in fields)
    detail = vectorizer.transform(features or description or text for text, _, features, description in fields)
    description = vectorizer.transform(description for _, _, _, description in fields)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(title + detail + description)
    title = tfidf.transform(title)
    detail = tfidf.transform(detail)
    description = tfidf.transform(description)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(613)
    model = ReviewEncoder(title.shape[1]).to(device)
    if checkpoint.exists():
        cached = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cached["catalog"] != key:
            raise ValueError(f"Catalog checkpoint {checkpoint} has different inputs")
        model.load_state_dict(cached["state"])
    else:
        print(f"Learning title-to-metadata agreement for {len(catalog):,} products", flush=True)
        fit_catalog(model, title, detail, description, device)
        temporary = checkpoint.with_suffix(".tmp.pt")
        torch.save({"catalog": key, "state": model.state_dict()}, temporary)
        temporary.replace(checkpoint)

    d_title = embed(model, title, document=True)
    d_features = embed(model, detail, document=False)
    d_description = embed(model, description, document=False)
    return vectorizer, tfidf, model, d_title, d_features, d_description


def borrow_review_prototypes(documents, labels, review_vectors, device):
    known_position = np.full(len(documents), -1, dtype=np.int32)
    known_position[labels] = np.arange(len(labels))
    source_docs = torch.as_tensor(documents[labels], device=device)
    local, broad, nearest, support = [], [], [], []
    with torch.inference_mode():
        for a in range(0, len(documents), 256):
            batch = torch.as_tensor(documents[a:a + 256], device=device)
            scores = batch @ source_docs.T
            positions = known_position[a:a + len(batch)]
            present = np.flatnonzero(positions >= 0)
            scores[present, positions[present]] = -torch.inf
            values, indices = scores.topk(48, dim=1)
            values, indices = values.cpu().numpy(), indices.cpu().numpy()
            relatives = review_vectors[indices[:, :8]]
            local.append(np.einsum("ij,ijd->id", softmax(18 * values[:, :8], axis=1), relatives))
            broad.append(review_vectors[indices].mean(axis=1))
            nearest.append(indices[:, :4])
            support.append(values[:, 0])
    return normalize(np.vstack(local)), normalize(np.vstack(broad)), np.vstack(nearest), np.concatenate(support)


def catalog_view_features(catalog, train, target, lookup, items, ends, output, use_review_bank=False):
    query_ids = [row["query_id"] for row in target]
    train_ids = [row["query_id"] for row in train]
    if output.is_file():
        with np.load(output, allow_pickle=False) as data:
            if (data["query_ids"].tolist() != query_ids or data["train_ids"].tolist() != train_ids
                    or not np.array_equal(data["items"], items) or not np.array_equal(data["ends"], ends)):
                raise ValueError(f"Feature cache {output} does not match the candidate inputs")
            return data["features"]

    vec, tfidf, model, titles, features, descriptions = prepare_catalog(
        catalog, output.parent / "catalog_views_pretrained.pt")

    def review_vectors(rows):
        texts = (words(review) for row in rows for review in row["reviews"])
        return embed(model, tfidf.transform(vec.transform(texts)), document=False).reshape(len(rows), 5, -1)

    q_train = review_vectors(train)
    q = review_vectors(target)
    gold = np.array([lookup[row["item_id"]] for row in train])
    pooled_train = normalize(q_train.mean(axis=1))
    pooled = normalize(q.mean(axis=1))
    translated = normalize(Ridge(alpha=6.).fit(pooled_train, titles[gold]).predict(pooled))
    mixed = normalize(.60 * titles + .30 * features + .10 * descriptions)
    if use_review_bank:
        device = model.dictionary.weight.device
        nearby, broad, donors, support = borrow_review_prototypes(mixed, gold, pooled_train, device)
        print(f"Built review prototypes for {len(mixed):,} items from neighboring products", flush=True)
    result = np.empty((len(items), 20 if use_review_bank else 12), dtype=np.float32)
    for start in range(0, len(target), 64):
        stop = min(start + 64, len(target))
        a, b = ends[start], ends[stop]
        row = np.repeat(np.arange(start, stop), np.diff(ends[start:stop + 1]))
        docs = items[a:b]
        q_part = q[row]
        by_title = np.einsum("qid,qd->qi", q_part, titles[docs])
        by_field = np.maximum(np.einsum("qid,qd->qi", q_part, features[docs]),
            np.einsum("qid,qd->qi", q_part, descriptions[docs]))
        cross = np.maximum(by_title, by_field)
        columns = [by_title.mean(1), by_title.max(1), np.partition(by_title, 3, axis=1)[:, 3],
            by_field.mean(1), by_field.max(1), np.partition(by_field, 3, axis=1)[:, 3],
            cross.mean(1), cross.min(1), (by_title >= by_field).mean(1),
            np.einsum("ij,ij->i", pooled[row], mixed[docs]),
            np.einsum("ij,ij->i", translated[row], titles[docs]),
            np.einsum("ij,ij->i", translated[row], mixed[docs])]
        if use_review_bank:
            neighbor_score = np.einsum("qid,qd->qi", q_part, nearby[docs])
            typical_score = np.einsum("qid,qd->qi", q_part, broad[docs])
            donor_score = np.einsum("qd,qnd->qn", pooled[row], pooled_train[donors[docs]])
            columns.extend([neighbor_score.mean(1), neighbor_score.max(1),
                np.partition(neighbor_score, 3, axis=1)[:, 3], typical_score.mean(1),
                (neighbor_score - typical_score).mean(1), donor_score.max(1), donor_score.mean(1), support[docs]])
        result[a:b] = np.column_stack(columns)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite catalog view features")
    temp = output.with_suffix(".tmp.npz")
    np.savez(temp, features=result, items=items, ends=ends, query_ids=query_ids, train_ids=train_ids)
    temp.replace(output)
    print(f"Saved catalog view features for {len(target):,} queries", flush=True)
    return result
