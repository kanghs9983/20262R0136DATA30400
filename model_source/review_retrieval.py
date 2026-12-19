"""Train a contrastive retriever that scores the five reviews individually."""
import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from torch import nn
from torch.nn import functional as F

from hybrid import dense_vectors
from main import load_encoder, queries, words
from neural import encode


class ReviewEncoder(nn.Module):
    def __init__(self, terms, width=128):
        super().__init__()
        self.dictionary = nn.EmbeddingBag(terms, width, mode="sum", sparse=True, include_last_offset=True)
        nn.init.normal_(self.dictionary.weight, std=.06)
        self.reviews = nn.Linear(width, width, bias=False)
        self.products = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.reviews.weight)
        nn.init.eye_(self.products.weight)

    def forward(self, matrix, document):
        device = self.dictionary.weight.device
        indices = torch.as_tensor(matrix.indices.astype(np.int64), device=device)
        offsets = torch.as_tensor(matrix.indptr.astype(np.int64), device=device)
        weights = torch.as_tensor(matrix.data, device=device)
        bag = self.dictionary(indices, offsets, per_sample_weights=weights)
        mapper = self.products if document else self.reviews
        return F.normalize(mapper(F.dropout(bag, .08, training=self.training)), dim=1)


def mine_neighbors(encoder, catalog, train, lookup, gold, device):
    state, weighted = load_encoder(encoder, catalog, train, lookup)
    q = dense_vectors(state, queries(train))
    d = torch.from_numpy(encode(state["model"], weighted)).to(device)
    result = []
    with torch.inference_mode():
        for a in range(0, len(q), 128):
            scores = torch.from_numpy(q[a:a + 128]).to(device) @ d.T
            g = torch.as_tensor(gold[a:a + len(scores)], device=device)
            scores.scatter_(1, g[:, None], -torch.inf)
            result.append(scores.topk(12, dim=1).indices.cpu().numpy())
    return np.vstack(result)


def train_encoder(q, docs, gold, negatives, device):
    torch.manual_seed(212)
    rng = np.random.default_rng(212)
    model = ReviewEncoder(docs.shape[1]).to(device)
    sparse = torch.optim.SparseAdam(model.dictionary.parameters(), lr=.008)
    dense = torch.optim.AdamW([*model.reviews.parameters(), *model.products.parameters()], lr=.002)
    for epoch in range(5):
        order = rng.permutation(len(gold))
        loss_values = []
        model.train()
        for first in range(0, len(order), 192):
            rows = order[first:first + 192]
            choices = rng.integers(0, negatives.shape[1], size=(len(rows), 2))
            wrong = np.take_along_axis(negatives[rows], choices, axis=1)
            candidates = np.unique(np.r_[gold[rows], wrong.ravel()])
            answer = torch.as_tensor(np.searchsorted(candidates, gold[rows]), device=device)
            review_rows = (5 * rows[:, None] + np.arange(5)).ravel()
            review_vectors = model(q[review_rows], document=False)
            doc_vectors = model(docs[candidates], document=True)
            sims = (review_vectors @ doc_vectors.T).reshape(len(rows), 5, -1)
            logits = (.70 * sims.mean(dim=1) + .30 * sims.max(dim=1).values) / .09
            backwards = logits[:, answer].T
            loss = .8 * F.cross_entropy(logits, answer) + .2 * F.cross_entropy(
                backwards, torch.arange(len(rows), device=device))
            sparse.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            loss.backward()
            sparse.step()
            dense.step()
            loss_values.append(float(loss.detach()))
        print(f"Review model epoch {epoch + 1}/5: loss {np.mean(loss_values):.4f}", flush=True)
    return model


def embed(model, matrix, document):
    model.eval()
    with torch.inference_mode():
        return np.vstack([model(matrix[i:i + 384], document).cpu().numpy()
            for i in range(0, len(matrix.indptr) - 1, 384)])


def retrieval_features(catalog, train, target, lookup, items, ends, encoder, output, *, pretrained=None):
    qids = [row["query_id"] for row in target]
    fit_ids = [row["query_id"] for row in train]
    if output.is_file():
        with np.load(output, allow_pickle=False) as data:
            if (data["query_ids"].tolist() != qids or data["fit_ids"].tolist() != fit_ids
                    or not np.array_equal(data["items"], items) or not np.array_equal(data["ends"], ends)):
                raise ValueError(f"Feature cache {output} does not match the candidate inputs")
            return data["features"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gold = np.array([lookup[row["item_id"]] for row in train])
    if pretrained is None:
        negatives = mine_neighbors(encoder, catalog, train, lookup, gold, device)
        print(f"Mined hard negatives for {len(train):,} training queries", flush=True)

    vectorizer = HashingVectorizer(n_features=2 ** 17, ngram_range=(1, 2), norm=None,
        alternate_sign=False, dtype=np.float32, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    metadata = [" ".join((words(p["title"]), words(p["title"]), words(p["store"]),
        words(p["features"])[:1200], words(p["description"])[:800])) for p in catalog]
    docs = vectorizer.transform(metadata)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(docs)
    docs = tfidf.transform(docs)

    def reviews(rows):
        return tfidf.transform(vectorizer.transform(words(review) for row in rows for review in row["reviews"]))

    model = pretrained if pretrained is not None else train_encoder(reviews(train), docs, gold, negatives, device)
    q = embed(model, reviews(target), document=False).reshape(len(target), 5, -1)
    d = embed(model, docs, document=True)
    result = np.empty((len(items), 5), dtype=np.float32)
    for start in range(0, len(target), 32):
        stop = min(start + 32, len(target))
        a, b = ends[start], ends[stop]
        rows = np.repeat(np.arange(start, stop), np.diff(ends[start:stop + 1]))
        sims = np.einsum("ijk,ik->ij", q[rows], d[items[a:b]])
        mean, maximum = sims.mean(1), sims.max(1)
        result[a:b] = np.column_stack([mean, maximum, np.sort(sims, axis=1)[:, -2], sims.min(1),
            .70 * mean + .30 * maximum])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite review retrieval features")
    temporary = output.with_suffix(".tmp.npz")
    np.savez(temporary, features=result, items=items, ends=ends, query_ids=qids, fit_ids=fit_ids)
    temporary.replace(output)
    print(f"Saved review retrieval features for {len(target):,} queries", flush=True)
    return result
