"""Learn a pairwise product ranker that reads evidence in individual reviews."""

import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn
from torch.nn import functional as F

from audit_ranker import validation_inputs
from main import bm25_index, catalog_texts, records, top, words
from v04_rival_fusion import rank_unseen, refine


class ReviewPairRanker(nn.Module):
    def __init__(self, vectors, idf):
        super().__init__()
        width, slots = 48, 3
        self.words = nn.Embedding.from_pretrained(vectors, padding_idx=0)
        self.register_buffer("idf", idf)
        self.project = nn.Sequential(nn.Linear(vectors.shape[1], width), nn.LayerNorm(width))
        self.review_context = nn.Conv1d(width, width, 3, padding=1, groups=8)
        self.product_slots = nn.Linear(width, slots)
        self.review_evidence = nn.Sequential(nn.Linear(3 * slots * 2 + width + 1, 72),
            nn.LayerNorm(72), nn.GELU(), nn.Dropout(.12), nn.Linear(72, 32))
        self.review_score = nn.Linear(32, 1)
        self.review_weight = nn.Linear(32, 1)
        self.compare = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 32), nn.Sigmoid())
        self.preference = nn.Linear(32, 1, bias=False)

    def encode_reviews(self, ids):
        mask = ids.ne(0)
        words = self.project(self.words(ids)) * mask.unsqueeze(-1)
        flat = words.flatten(0, 1).transpose(1, 2)
        context = self.review_context(flat).transpose(1, 2).reshape_as(words)
        return F.normalize(words + .35 * F.gelu(context), dim=-1) * mask.unsqueeze(-1)

    def encode_products(self, ids):
        words = self.project(self.words(ids))
        mask = ids.ne(0)
        weights = self.product_slots(words).masked_fill(~mask.unsqueeze(-1), -1e4).softmax(dim=-2)
        slots = torch.einsum("bcfts,bcfth->bcfsh", weights, words * mask.unsqueeze(-1))
        return F.normalize(slots.flatten(2, 3), dim=-1)

    def read_evidence(self, review_ids, review, product_ids, product):
        mask = review_ids.ne(0)
        similarity = torch.einsum("bcsh,brth->bcrst", product, review)
        similarity = similarity.masked_fill(~mask[:, None, :, None, :], -1.)
        support = (8. * similarity).softmax(dim=-1)
        attended = torch.einsum("bcrst,brth->bcrsh", support, review)
        common_content = (attended * product.unsqueeze(2)).mean(dim=3)
        title_ids = product_ids[:, :, 0, :]
        exact = (title_ids[:, :, None, :, None] == review_ids[:, None, :, None, :]).any(dim=-1)
        title_weight = self.idf[title_ids]
        exact = (exact * title_weight.unsqueeze(2)).sum(dim=-1) / title_weight.sum(dim=-1).clamp_min(1.)[:, :, None]
        return self.review_evidence(torch.cat([similarity.max(dim=-1).values,
            (support * similarity).sum(dim=-1), common_content, exact.unsqueeze(-1)], dim=-1))

    def score_candidates(self, evidence, review_mask, rivals):
        weights = self.review_weight(evidence).squeeze(-1).masked_fill(~review_mask[:, None, :], -1e4).softmax(dim=-1)
        unary = (self.review_score(evidence).squeeze(-1) * weights).sum(dim=-1)
        batch = torch.arange(len(evidence), device=evidence.device)[:, None, None]
        pair_scores = self.compare_reviews(evidence.unsqueeze(2), evidence[batch, rivals], review_mask)
        return unary + pair_scores.mean(dim=-1)

    def compare_reviews(self, left, right, review_mask):
        difference = left - right
        gate = self.compare(torch.cat((left + right, difference.abs()), dim=-1))
        wins = self.preference(difference * gate).squeeze(-1)
        active = review_mask[:, None, None, :]
        return (wins * active).sum(dim=-1) / active.sum(dim=-1).clamp_min(1)


def token_ids(tokenizer, vocabulary, texts, limit):
    result = np.zeros((len(texts), limit), dtype=np.int32)
    for i, text in enumerate(texts):
        ids = [vocabulary[token] + 1 for token in tokenizer(text) if token in vocabulary]
        if len(ids) > limit:
            head = (2 * limit) // 3
            ids = ids[:head] + ids[-(limit - head):]
        result[i, :len(ids)] = ids
    return result


def catalog_inputs(state, catalog, device):
    vectors = state["model"].embedding.weight.detach().float()
    vectors = torch.cat((torch.zeros_like(vectors[:1]), F.normalize(vectors)), dim=0).to(device)
    idf = torch.from_numpy(np.r_[0., state["tfidf"].idf_].astype(np.float32)).to(device)
    vectorizer = state["vectorizer"]
    analyze, vocabulary = vectorizer.build_analyzer(), vectorizer.vocabulary_
    fields = [[f"{words(item['title'])} {words(item['store'])}" for item in catalog],
        [words(item["features"]) for item in catalog], [words(item["description"]) for item in catalog]]
    products = torch.as_tensor(np.stack([token_ids(analyze, vocabulary, field, 24) for field in fields], axis=1),
        device=device, dtype=torch.int32)
    return products, vectors, idf


def review_inputs(state, queries, device):
    vectorizer = state["vectorizer"]
    texts = [words(review) for query in queries for review in query["reviews"]]
    ids = token_ids(vectorizer.build_analyzer(), vectorizer.vocabulary_, texts, 80)
    return torch.as_tensor(ids.reshape(len(queries), 5, -1), device=device, dtype=torch.int32)


@torch.inference_mode()
def pooled_vectors(ids, vectors, idf):
    result = []
    for batch in ids.split(256):
        local = vectors[batch] * idf[batch].unsqueeze(-1)
        result.append(F.normalize(local.sum(dim=-2).sum(dim=-2)))
    return torch.cat(result, dim=0)


@torch.inference_mode()
def mine_candidates(title, metadata, queries, positives=None, depth=64):
    recalled, siblings, strengths = [], [], []
    for first in range(0, len(queries), 128):
        batch = queries[first:first + 128]
        scores = .55 * (batch @ title.T) + .45 * (batch @ metadata.T)
        if positives is not None:
            gold = positives[first:first + len(batch)]
            row = torch.arange(len(batch), device=scores.device)
            scores[row, gold] = -torch.inf
            sibling_score = .8 * (title[gold] @ title.T) + .2 * (metadata[gold] @ metadata.T)
            sibling_score[row, gold] = -torch.inf
            siblings.append(sibling_score.topk(depth).indices.cpu().numpy())
        best = scores.topk(depth)
        recalled.append(best.indices.cpu().numpy())
        strengths.append(best.values.cpu().numpy())
    return np.vstack(recalled), np.vstack(siblings) if siblings else None, np.vstack(strengths)


def neighbor_positions(title, ids):
    vectors = title[ids]
    similarity = vectors @ vectors.transpose(1, 2)
    similarity.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    return similarity.topk(min(3, ids.shape[1] - 1), dim=-1).indices


def sample_challengers(retrieved, siblings, rng):
    result = np.empty((len(retrieved), 12), dtype=np.int64)
    for row, (retrieval, sibling) in enumerate(zip(retrieved, siblings)):
        mixed = np.column_stack((rng.choice(retrieval[:24], 6, replace=False),
            rng.choice(sibling[:24], 6, replace=False))).ravel()
        ordered = dict.fromkeys([retrieval[0], sibling[0], *mixed, *retrieval])
        result[row] = list(ordered)[:result.shape[1]]
    return result


def train_ranker(model, products, title, reviews, gold, recalled, siblings, epochs, batch_size, lr=.0015):
    rng = np.random.default_rng(57)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.015)
    for epoch in range(epochs):
        model.train()
        candidates = torch.as_tensor(np.column_stack((gold, sample_challengers(recalled, siblings, rng))),
            device=reviews.device)
        order = torch.as_tensor(rng.permutation(len(gold)), device=reviews.device)
        total = 0.
        for i, batch in enumerate(order.split(batch_size), 1):
            ids, review_ids = candidates[batch], reviews[batch]
            product_ids = products[ids]
            mask = review_ids.ne(0).any(dim=-1)
            review = model.encode_reviews(review_ids)
            product = model.encode_products(product_ids)
            evidence = model.read_evidence(review_ids, review, product_ids, product)
            scores = model.score_candidates(evidence, mask, neighbor_positions(title, ids))
            pair = model.compare_reviews(evidence[:, :1, None], evidence[:, None, 1:], mask)
            tenth = scores[:, 1:].topk(10, dim=1).values[:, -1]
            loss = .55 * F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))
            loss = loss + .30 * F.softplus(-pair).mean() + .15 * F.softplus(tenth - scores[:, 0] + .25).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += float(loss.detach())
            if i % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, batch {i}: mean loss {total / i:.4f}", flush=True)
        print(f"Epoch {epoch + 1}/{epochs}: mean loss {total / i:.4f}", flush=True)


@torch.inference_mode()
def score(model, products, title, reviews, candidates, batch_size):
    model.eval()
    result = []
    for first in range(0, len(candidates), batch_size):
        ids = torch.as_tensor(candidates[first:first + batch_size], device=reviews.device)
        review_ids = reviews[first:first + len(ids)]
        review = model.encode_reviews(review_ids)
        evidence = []
        for part in ids.split(16, dim=1):
            product_ids = products[part]
            evidence.append(model.read_evidence(review_ids, review, product_ids, model.encode_products(product_ids)))
        values = model.score_candidates(torch.cat(evidence, dim=1), review_ids.ne(0).any(dim=-1),
            neighbor_positions(title, ids))
        result.append(values.cpu().numpy())
        if (first + len(ids)) % 1024 == 0:
            print(f"Ranked {first + len(ids):,}/{len(candidates):,} queries", flush=True)
    return np.vstack(result)


def standardized(scores):
    ranks = np.sort(scores, axis=1)
    return (scores - ranks[:, [-10]]) / np.maximum(ranks[:, [-5]] - ranks[:, [-25]], 1e-5)


def lexical_candidates(state, catalog, texts, extra=None):
    vectorizer, tfidf = state["vectorizer"], state["tfidf"]
    document_index = bm25_index(vectorizer.transform(catalog_texts(catalog)).tocsr())
    title_index = tfidf.transform(vectorizer.transform(words(item["title"]) for item in catalog)).T.tocsr()
    queries = vectorizer.transform(texts).tocsr()
    candidates, strengths = [], []
    for first in range(0, len(texts), 64):
        counts = queries[first:first + 64]
        title = (tfidf.transform(counts) @ title_index).toarray()
        counts.data = np.log1p(counts.data)
        body = (counts @ document_index).toarray()
        combined = .55 * title / np.maximum(title.max(axis=1, keepdims=True), 1e-6)
        combined += .45 * body / np.maximum(body.max(axis=1, keepdims=True), 1e-6)
        chosen = top(combined, 64)
        if extra is not None:
            additional = [row[~np.isin(row, prior)][:32]
                for prior, row in zip(chosen, extra[first:first + len(chosen)], strict=True)]
            chosen = np.column_stack((chosen, np.vstack(additional)))
        candidates.append(chosen)
        strengths.append(np.take_along_axis(combined, chosen, axis=1))
    return np.vstack(candidates), np.vstack(strengths)


def evaluate_warm(model, products, title, warm_reviews, candidates, initial, answer):
    direct = score(model, products, title, warm_reviews, candidates, 16)
    answer = answer[:, None]
    warm = {"queries": len(answer), "candidate_coverage_hits": int((candidates == answer).any(axis=1).sum()),
        "catalog_retrieval_hits": int((candidates[:, :10] == answer).any(axis=1).sum())}
    for weight in (.25, .5, .75, 1.):
        scores = (1 - weight) * standardized(initial) + weight * standardized(direct)
        ranked = np.take_along_axis(candidates, np.lexsort((candidates, -scores), axis=1)[:, :10], axis=1)
        warm[str(weight)] = int((ranked == answer).any(axis=1).sum())
    return warm


@torch.inference_mode()
def shortlist_challengers(items, gold, title):
    retrieval, siblings = [], []
    for first in range(0, len(items), 128):
        block = torch.as_tensor(items[first:first + 128], device=title.device)
        positive = torch.as_tensor(gold[first:first + len(block)], device=title.device)
        not_gold = block.ne(positive[:, None])
        retrieval.append(block[not_gold].reshape(len(block), -1)[:, :64].cpu().numpy())
        close = torch.einsum("bnd,bd->bn", title[block], title[positive]).masked_fill(~not_gold, -torch.inf)
        siblings.append(block.gather(1, close.topk(64, dim=1).indices).cpu().numpy())
    return np.vstack(retrieval), np.vstack(siblings)


def adapt_and_score(args, model, products, title, reviews, items, gold, candidates):
    available = (items == gold[:, None]).any(axis=1)
    recalled, siblings = shortlist_challengers(items[available], gold[available], title)
    positions = np.full(len(items), -1, dtype=np.int32)
    positions[available] = np.arange(available.sum())
    result = np.empty(candidates.shape, dtype=np.float32)
    for fold, (fit, held) in enumerate(GroupKFold(4).split(gold, groups=gold), 1):
        fit = fit[available[fit]]
        adapted = copy.deepcopy(model)
        pool = positions[fit]
        print(f"Adapting to actual shortlist candidates, fold {fold}/4", flush=True)
        train_ranker(adapted, products, title, reviews[fit], gold[fit], recalled[pool], siblings[pool],
            args.adapt_epochs, args.batch_size, lr=.00045)
        result[held] = score(adapted, products, title, reviews[held], candidates[held], 16)
    return result


def primary_validation(args, model, products, title, reviews, held, catalog_ids):
    cache = args.v04 / "valid_features.npz"
    items, gold, known_items = validation_inputs(cache, args.data / "train_gold.json")
    if items.shape[1] <= 64:
        raise ValueError("Pairwise validation requires at least 65 products per cached shortlist")
    with np.load(cache, allow_pickle=False) as data:
        if data["item_ids"].tolist() != catalog_ids or data["query_ids"].tolist() != [row["query_id"] for row in held]:
            raise ValueError("The v04 candidate cache has different inputs")
    v04 = np.load(args.v04 / "oof_rank_scores_ensemble_relative.npy", allow_pickle=False).reshape(items.shape)
    rival = np.load(args.v08 / "oof_rank_scores_ensemble_relative_rivals.npy", allow_pickle=False).reshape(items.shape)
    seen = np.isin(np.arange(len(catalog_ids)), known_items)
    head = np.take_along_axis(items, np.lexsort((items, -v04), axis=1)[:, :10], axis=1)
    anchor = refine(items, v04, rival, head, seen)
    v08 = .7 * v04 + .3 * rival
    positions = np.lexsort((items, -v08), axis=1)[:, :64]
    candidates = np.take_along_axis(items, positions, axis=1)
    if args.adapt_epochs:
        direct = adapt_and_score(args, model, products, title, reviews, items, gold, candidates)
    else:
        direct = score(model, products, title, reviews, candidates, 16)
    original = np.take_along_axis(v08, positions, axis=1)
    report = {"queries": len(gold), "v08_hits": int((anchor == gold[:, None]).any(axis=1).sum()),
        "candidate_coverage_hits": int((candidates == gold[:, None]).any(axis=1).sum())}
    for weight in (.25, .5, .75, 1.):
        blended = (1 - weight) * standardized(original) + weight * standardized(direct)
        ranked = np.take_along_axis(candidates, np.lexsort((candidates, -blended), axis=1)[:, :10], axis=1)
        extended = standardized(v08) - 10.
        np.put_along_axis(extended, positions, blended, axis=1)
        fixed = rank_unseen(items, extended, anchor, seen)
        report[str(weight)] = {"hits": int((ranked == gold[:, None]).any(axis=1).sum()),
            "fixed_allocation_hits": int((fixed == gold[:, None]).any(axis=1).sum())}
    np.savez(args.out / "cold_scores.npz", scores=direct, items=candidates,
        query_ids=[row["query_id"] for row in held], catalog_ids=catalog_ids)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--encoder", type=Path, default=Path("outputs/validate_dense_model.joblib"))
    parser.add_argument("--v04", type=Path, default=Path("outputs/v04"))
    parser.add_argument("--v08", type=Path, default=Path("outputs/v08"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v10_pairwise"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--adapt-epochs", type=int, default=0,
        help="Add product-grouped out-of-fold training on negatives drawn from the actual v04 shortlist")
    parser.add_argument("--warm-checkpoint", type=Path,
        help="Evaluate a saved checkpoint on the withheld reviews using lexical candidates")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.adapt_epochs < 0:
        parser.error("Require positive training epochs and batch size, and nonnegative adaptation epochs")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(57)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    catalog_ids = [item["item_id"] for item in catalog]
    index = {item: i for i, item in enumerate(catalog_ids)}
    train_ids, held_ids = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(
        labeled, groups=[row["item_id"] for row in labeled]))
    train, held = [labeled[i] for i in train_ids], [labeled[i] for i in held_ids]
    state = joblib.load(args.encoder)
    supervised_encoder = bool(state["train_query_ids"])
    train_query_ids = [row["query_id"] for row in train]
    if (state["item_ids"] != catalog_ids
            or (supervised_encoder and set(state["train_query_ids"]) != set(train_query_ids))):
        raise ValueError("Use an encoder fitted to this catalog and, for LTR, the current cold training split")
    if args.warm_checkpoint and supervised_encoder:
        parser.error("The withheld-review benchmark requires catalog-only encoder weights")

    products, vectors, idf = catalog_inputs(state, catalog, device)
    train_reviews = review_inputs(state, train, device)
    warm_rows = np.empty(0, dtype=np.int64)
    if not supervised_encoder:
        warm_rows = np.sort(np.random.default_rng(771).choice(len(train), 1000, replace=False))
        warm_reviews = train_reviews[warm_rows].clone()
        warm_reviews[:, :3] = 0
        train_reviews[warm_rows, 3:] = 0
    title = pooled_vectors(products[:, :1], vectors, idf)
    positives = np.asarray([index[row["item_id"]] for row in train])
    model = ReviewPairRanker(vectors, idf).to(device)
    if args.warm_checkpoint:
        saved = torch.load(args.warm_checkpoint, map_location=device, weights_only=True)
        if (saved["train_query_ids"] != [row["query_id"] for row in train]
                or saved["withheld_warm_rows"] != warm_rows.tolist() or saved["encoder"] != str(args.encoder)):
            raise ValueError("The checkpoint was trained with different reviews or a different encoder")
        model.load_state_dict(saved["weights"])
        texts = [words(train[row]["reviews"][3:]) for row in warm_rows]
        candidates, initial = lexical_candidates(state, catalog, texts)
        report = evaluate_warm(model, products, title, warm_reviews, candidates, initial, positives[warm_rows])
        output = json.dumps(report, indent=2)
        (args.out / "warm_lexical_metrics.json").write_text(output + "\n", encoding="utf-8")
        print(output, flush=True)
        return

    metadata = pooled_vectors(products, vectors, idf)
    gold = torch.as_tensor(positives, device=device)
    reviewed = pooled_vectors(train_reviews, vectors, idf)
    recalled, siblings, _ = mine_candidates(title, metadata, reviewed, gold)
    print(f"Mined query and product rivals for {len(train):,} training queries on {device}", flush=True)

    train_ranker(model, products, title, train_reviews, positives, recalled, siblings, args.epochs, args.batch_size)
    model_path = args.out / "pairwise_model.pt"
    temporary = model_path.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "encoder": str(args.encoder),
        "train_query_ids": train_query_ids, "withheld_warm_rows": warm_rows.tolist()}, temporary)
    temporary.replace(model_path)
    report = {"cold": primary_validation(args, model, products, title, review_inputs(state, held, device), held, catalog_ids)}
    if not supervised_encoder:
        candidates, _, initial = mine_candidates(title, metadata, pooled_vectors(warm_reviews, vectors, idf))
        report["warm_with_two_withheld_reviews"] = evaluate_warm(model, products, title, warm_reviews,
            candidates, initial, positives[warm_rows])
    output = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
