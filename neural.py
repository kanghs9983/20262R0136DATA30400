"""Local neural bi-encoder: metadata contrastive pretraining, then listwise LTR.

No external model, data, or service is used. The embedding table starts from
catalog-only LSA and is then updated by PyTorch, including during LTR.
"""
import copy

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from torch import nn
from torch.nn import functional as F


class BiEncoder(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.embedding = nn.EmbeddingBag.from_pretrained(
            torch.tensor(initial, dtype=torch.float32), freeze=False,
            mode="sum", sparse=True, include_last_offset=True,
        )

    def forward(self, matrix, dropout=0.0):
        weights = torch.from_numpy(matrix.data.copy())
        if dropout:
            weights = F.dropout(weights, p=dropout, training=True)
        out = self.embedding(
            torch.from_numpy(matrix.indices.astype(np.int64)),
            torch.from_numpy(matrix.indptr.astype(np.int64)),
            per_sample_weights=weights,
        )
        return F.normalize(out, dim=1)


def encode(model, matrix, batch_size=256):
    model.eval()
    with torch.no_grad():
        return np.vstack([
            model(matrix[i:i + batch_size]).numpy()
            for i in range(0, matrix.shape[0], batch_size)
        ])


def fit_dense(matrix, dimensions, epochs, batch_size, lr):
    torch.manual_seed(42)
    dimensions = min(dimensions, min(matrix.shape) - 1)
    svd = TruncatedSVD(n_components=dimensions, random_state=42)
    svd.fit(matrix)
    model = BiEncoder(svd.components_.T.copy())
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    rng = np.random.default_rng(42)
    history = []
    # Two independently dropped views of each metadata document. Correct
    # documents are the diagonal; other batch documents are negatives.
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(matrix.shape[0])
        for start in range(0, len(order), batch_size):
            batch = matrix[order[start:start + batch_size]]
            if batch.shape[0] < 2:
                continue
            left, right = model(batch, .2), model(batch, .2)
            scores = left @ right.T / .07
            labels = torch.arange(len(left))
            loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        value = float(np.mean(losses))
        history.append(value)
        print(f"dense epoch {epoch + 1}/{epochs}: loss={value:.5f}", flush=True)
    return model, history


def fit_ltr(base, queries, documents, gold, hard_negatives, epochs, batch_size, lr):
    # A cache hit must not change dropout randomness relative to a cold run.
    torch.manual_seed(42)
    model = copy.deepcopy(base)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    rng = np.random.default_rng(43)
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(len(gold))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            # One BM25 hard negative per query, plus all other batch positives.
            # Unique candidate IDs prevent duplicate-positive false negatives.
            candidates = np.unique(np.concatenate([gold[batch], hard_negatives[batch]]))
            labels = torch.from_numpy(np.searchsorted(candidates, gold[batch]))
            q = model(queries[batch], .1)
            d = model(documents[candidates], .1)
            loss = F.cross_entropy(q @ d.T / .07, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        value = float(np.mean(losses))
        history.append(value)
        print(f"ltr epoch {epoch + 1}/{epochs}: loss={value:.5f}", flush=True)
    return model, history


def refine_ltr(base, full_reviews, partial_reviews, documents, gold, epochs, batch_size, lr):
    """Train on dense hard negatives and partial review sets."""
    from main import top

    torch.manual_seed(44)
    rng = np.random.default_rng(44)
    model = copy.deepcopy(base)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        # Refresh the first-stage errors as the encoder changes.
        if epoch % 2 == 0:
            q = encode(model, full_reviews)
            d = encode(model, documents)
            mined = []
            for start in range(0, len(q), 128):
                scores = q[start:start + 128] @ d.T
                scores[np.arange(len(scores)), gold[start:start + len(scores)]] = -np.inf
                mined.append(top(scores, min(8, documents.shape[0] - 1)))
            negatives = np.vstack(mined)
        model.train()
        losses = []
        order = rng.permutation(len(gold))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            extra = negatives[batch, epoch % negatives.shape[1]]
            candidates = np.unique(np.concatenate([gold[batch], extra]))
            labels = torch.from_numpy(np.searchsorted(candidates, gold[batch]))
            positive_docs = model(documents[candidates], .1)
            full_scores = model(full_reviews[batch], .1) @ positive_docs.T / .07
            partial_scores = model(partial_reviews[epoch % len(partial_reviews)][batch], .1) @ positive_docs.T / .07
            loss = .75 * F.cross_entropy(full_scores, labels) + .25 * F.cross_entropy(partial_scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        value = float(np.mean(losses))
        history.append(value)
        print(f"hard LTR epoch {epoch + 1}/{epochs}: loss={value:.5f}", flush=True)
    return model, history
