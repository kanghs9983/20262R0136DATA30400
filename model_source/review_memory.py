"""Learn to identify a product from independent sets of its reviews."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from check_submission import check
from main import catalog_texts, records, submit, words
from pairwise_review_ranker import lexical_candidates, standardized
from review_retrieval import ReviewEncoder, embed
from v04_rival_fusion import load_test_scores, read_anchors


def review_mask(rows):
    return np.asarray([[bool(words(review).strip()) for review in row["reviews"]] for row in rows])


def review_matrix(vectorizer, rows, mask):
    return vectorizer.transform(words(review) if include else ""
        for row, selected in zip(rows, mask, strict=True) for review, include in zip(row["reviews"], selected, strict=True))


def pooled(reviews, mask):
    return F.normalize((reviews * mask.unsqueeze(-1)).sum(dim=-2), dim=-1)


def cross_view_similarity(left, left_mask, right, right_mask):
    centroid = pooled(left, left_mask) @ pooled(right, right_mask).T
    pairs = torch.einsum("brd,nsd->bnrs", left, right)
    from_left = pairs.masked_fill(~right_mask[None, :, None, :], -1.).max(dim=3).values
    from_right = pairs.masked_fill(~left_mask[:, None, :, None], -1.).max(dim=2).values
    recall = (from_left * left_mask[:, None, :]).sum(dim=-1) / left_mask.sum(dim=1).clamp_min(1)[:, None]
    precision = (from_right * right_mask[None, :, :]).sum(dim=-1) / right_mask.sum(dim=1).clamp_min(1)[None, :]
    return .70 * centroid + .15 * (recall + precision)


def training_order(rng, categories, epoch):
    if epoch % 2 == 0:
        return rng.permutation(len(categories))
    groups = {}
    for i, category in enumerate(categories):
        groups.setdefault(category, []).append(i)
    names = list(groups)
    return np.concatenate([rng.permutation(groups[names[i]]) for i in rng.permutation(len(names))])


def train_memory(reviews, documents, gold, visible, categories, args, device):
    model = ReviewEncoder(documents.shape[1], width=96).to(device)
    sparse = torch.optim.SparseAdam(model.dictionary.parameters(), lr=.008)
    dense = torch.optim.AdamW([*model.reviews.parameters(), *model.products.parameters()], lr=.0015)
    rng = np.random.default_rng(841)
    for epoch in range(args.epochs):
        model.train()
        order = training_order(rng, categories, epoch)
        loss_total, batches = 0., 0
        for first in range(0, len(order), args.batch_size):
            rows = order[first:first + args.batch_size]
            if len(rows) < 2:
                continue
            ranks = np.argsort(rng.random((len(rows), 5)) + 2 * ~visible[rows], axis=1)
            picked = (rows[:, None] * 5 + ranks).ravel()
            mask = torch.as_tensor(np.take_along_axis(visible[rows], ranks, axis=1), device=device)
            represented = model(reviews[picked], document=False).reshape(len(rows), 5, -1)
            left, right = represented[:, :2], represented[:, 2:]
            left_mask, right_mask = mask[:, :2], mask[:, 2:]
            metadata = model(documents[gold[rows]], document=True)
            across_reviews = cross_view_similarity(left, left_mask, right, right_mask)
            across_metadata = .5 * (pooled(left, left_mask) + pooled(right, right_mask)) @ metadata.T
            answer = torch.arange(len(rows), device=device)
            review_loss = .5 * (F.cross_entropy(across_reviews / .08, answer)
                + F.cross_entropy(across_reviews.T / .08, answer))
            metadata_loss = .5 * (F.cross_entropy(across_metadata / .08, answer)
                + F.cross_entropy(across_metadata.T / .08, answer))
            loss = .65 * review_loss + .35 * metadata_loss
            sparse.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            loss.backward()
            sparse.step()
            dense.step()
            loss_total += float(loss.detach())
            batches += 1
        print(f"Review memory epoch {epoch + 1}/{args.epochs}: loss={loss_total / batches:.4f}", flush=True)
    return model


@torch.inference_mode()
def candidate_scores(q, qmask, items, metadata, references, rmask, ref_index):
    source, reference = [], []
    ref_centroids = pooled(references, rmask)
    for first in range(0, len(items), 96):
        ids = torch.as_tensor(items[first:first + 96], device=q.device)
        review = q[first:first + len(ids)]
        mask = qmask[first:first + len(ids)]
        center = pooled(review, mask)
        selected = ref_index[ids]
        ref = references[selected.clamp_min(0)]
        valid = rmask[selected.clamp_min(0)]
        products = metadata[ids]
        meta = torch.einsum("bd,bkd->bk", center, products)
        matches = torch.einsum("brd,bksd->bkrs", review, ref)
        cover = matches.masked_fill(~valid[:, :, None, :], -1.).max(dim=-1).values
        support = (cover * mask[:, None, :]).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)[:, None]
        centered = torch.einsum("bd,bkd->bk", center, ref_centroids[selected.clamp_min(0)])
        affinity = .65 * centered + .35 * support
        source.append(meta.cpu().numpy())
        reference.append(affinity.masked_fill(selected < 0, torch.nan).cpu().numpy())
    return np.vstack(source), np.vstack(reference)


@torch.inference_mode()
def memory_candidates(query, mask, metadata, references, reference_mask, indexed):
    refs = pooled(references[:len(indexed)], reference_mask[:len(indexed)])
    docs = metadata[indexed]
    candidates = []
    for views, active in zip(query.split(128), mask.split(128), strict=True):
        vector = pooled(views, active)
        scores = .8 * (vector @ refs.T) + .2 * (vector @ docs.T)
        candidates.append(indexed[scores.topk(96, dim=1).indices.cpu().numpy()])
    return np.vstack(candidates)


def interquartile_range(values):
    lower, upper = np.percentile(values, [25, 75])
    return max(float(upper - lower), 1e-5)


def reorder_known(items, old_scores, supported, anchors, known, weight):
    result = anchors.copy()
    for i, (item, anchor) in enumerate(zip(items, anchors, strict=True)):
        slots = known[anchor]
        available = np.isfinite(supported[i])
        if not slots.any():
            continue
        prior, signal = old_scores[i, available], supported[i, available]
        if available.sum() < int(slots.sum()):
            raise ValueError("An indexed anchor product is missing from the candidate list")
        rank = prior / interquartile_range(prior) + weight * signal / interquartile_range(signal)
        candidates = item[available]
        result[i, slots] = candidates[np.lexsort((candidates, -rank))[:slots.sum()]]
    return result


def evaluate(items, initial, metadata, memory, known, gold, is_warm):
    anchors = items[:, :10]
    report = {"queries": len(items), "warm_queries": int(is_warm.sum()),
        "candidate_coverage": int((items == gold[:, None]).any(axis=1).sum())}

    def hits(ranked):
        found = (ranked == gold[:, None]).any(axis=1)
        return {"all": int(found.sum()), "warm": int((found & is_warm).sum()), "cold": int((found & ~is_warm).sum())}

    report["lexical"] = hits(anchors)
    report["metadata_blend"] = {}
    report["known_slots_only"] = {}
    signal = np.where(np.isfinite(memory), .65 * memory + .35 * metadata, np.nan)
    for weight in (.25, .5, .75, 1.):
        scores = (1 - weight) * standardized(initial) + weight * standardized(metadata)
        order = np.lexsort((items, -scores), axis=1)[:, :10]
        report["metadata_blend"][str(weight)] = hits(np.take_along_axis(items, order, axis=1))
        ranked = reorder_known(items, initial, signal, anchors, known, weight)
        report["known_slots_only"][str(weight)] = hits(ranked)
    return report


def load_memory(checkpoint, gold, warm, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["training_products"] != gold.tolist() or saved["warm_rows"] != warm.tolist():
        raise ValueError("The review memory checkpoint uses a different data split")
    tfidf = joblib.load(checkpoint.with_name("review_idf.joblib"))
    model = ReviewEncoder(len(tfidf.idf_), width=96).to(device)
    model.load_state_dict(saved["weights"])
    return model, tfidf


def predict(args, model, tfidf, vectorizer, raw_docs, labeled, lookup, device):
    items, query_ids, item_ids, v04, rivals = load_test_scores(args.v08)
    queries = records(args.data / "test_queries.json")
    if item_ids.tolist() != list(lookup) or query_ids.tolist() != [row["query_id"] for row in queries]:
        raise ValueError("Catalog or query order differs from the v08 score cache")
    indexed = np.array([lookup[row["item_id"]] for row in labeled])
    ref_index = np.full(len(lookup), -1, dtype=np.int32)
    ref_index[indexed] = np.arange(len(indexed))
    known = ref_index >= 0
    anchors = read_anchors(args.anchor, query_ids, item_ids)
    references_valid = review_mask(labeled)
    query_valid = review_mask(queries)
    ref_weights = tfidf.transform(review_matrix(vectorizer, labeled, references_valid))
    query_weights = tfidf.transform(review_matrix(vectorizer, queries, query_valid))
    references = torch.as_tensor(embed(model, ref_weights, document=False).reshape(len(labeled), 5, -1), device=device)
    query = torch.as_tensor(embed(model, query_weights, document=False).reshape(len(queries), 5, -1), device=device)
    documents = torch.as_tensor(embed(model, tfidf.transform(raw_docs), document=True), device=device)
    metadata, memory = candidate_scores(query, torch.as_tensor(query_valid, device=device), items, documents,
        references, torch.as_tensor(references_valid, device=device), torch.as_tensor(ref_index, device=device))
    supported = .65 * memory + .35 * metadata
    ranked = reorder_known(items, .7 * v04 + .3 * rivals, supported, anchors, known, args.strength)
    if not np.array_equal(known[ranked], known[anchors]) or not np.array_equal(ranked[~known[anchors]], anchors[~known[anchors]]):
        raise ValueError("The refinement changed an unseen-product slot")
    output = args.out / "predictions_review_memory.csv"
    submit(None, output, query_ids, item_ids[ranked])
    check(output, args.data)
    changes = {"queries": len(ranked), "changed_top_ten": int(np.any(ranked != anchors, axis=1).sum()),
        "changed_top_ten_membership": int(np.any(np.sort(ranked) != np.sort(anchors), axis=1).sum()),
        "strength": args.strength}
    (args.out / "prediction_changes.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(changes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--encoder", type=Path, default=Path("outputs/validate_dense_model.joblib"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v11_memory"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint", type=Path,
        help="Re-evaluate a trained model using the review IDF next to its checkpoint")
    parser.add_argument("--predict", action="store_true", help="Rerank only the known-product slots in a submission")
    parser.add_argument("--v08", type=Path, default=Path("outputs/v08"))
    parser.add_argument("--anchor", type=Path, default=Path("submission/v09_v08_variant_fusion/2024320335_final.csv"))
    parser.add_argument("--strength", type=float, default=.75)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Require positive epochs and a batch size of at least two")
    if args.strength < 0 or (args.predict and not args.checkpoint):
        parser.error("Require nonnegative strength and a trained checkpoint for prediction")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(841)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    item_ids = [row["item_id"] for row in catalog]
    lookup = {product: i for i, product in enumerate(item_ids)}
    fit, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(
        labeled, groups=[row["item_id"] for row in labeled]))
    train, valid = [labeled[i] for i in fit], [labeled[i] for i in held]
    gold = np.array([lookup[row["item_id"]] for row in train])
    held_gold = np.array([lookup[row["item_id"]] for row in valid])
    warm = np.sort(np.random.default_rng(771).choice(len(train), 1000, replace=False))
    visible = review_mask(train)
    visible[warm, 3:] = False
    if (visible.sum(axis=1) < 3).any():
        raise ValueError("Each training product needs at least three visible reviews")

    vectorizer = HashingVectorizer(n_features=2 ** 16, ngram_range=(1, 2), norm=None,
        alternate_sign=False, dtype=np.float32, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    raw_docs = vectorizer.transform(catalog_texts(catalog))
    if args.predict:
        model, tfidf = load_memory(args.checkpoint, gold, warm, device)
        predict(args, model, tfidf, vectorizer, raw_docs, labeled, lookup, device)
        return
    raw_reviews = review_matrix(vectorizer, train, visible)
    if args.checkpoint:
        model, tfidf = load_memory(args.checkpoint, gold, warm, device)
    else:
        tfidf = TfidfTransformer(sublinear_tf=True).fit(vstack((raw_docs, raw_reviews)))
    documents = tfidf.transform(raw_docs).tocsr()
    reviews = tfidf.transform(raw_reviews).tocsr()
    del raw_docs, raw_reviews
    categories = [" > ".join(row["category_path"].split(" > ")[:2]) for row in train]
    if not args.checkpoint:
        model = train_memory(reviews, documents, gold, visible, categories, args, device)
        checkpoint = args.out / "memory_model.pt"
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"weights": model.state_dict(), "training_products": gold.tolist(), "warm_rows": warm.tolist()}, temporary)
        temporary.replace(checkpoint)
        joblib.dump(tfidf, args.out / "review_idf.joblib")

    metadata = torch.as_tensor(embed(model, documents, document=True), device=device)
    train_reference = torch.as_tensor(embed(model, reviews, document=False).reshape(len(train), 5, -1), device=device)
    warm_refs = np.arange(len(valid)) % 2 == 0
    held_reference_rows = [row for row, include in zip(valid, warm_refs, strict=True) if include]
    held_reference_mask = review_mask(held_reference_rows)
    held_reference_mask[:, 3:] = False
    held_reference_weights = tfidf.transform(review_matrix(vectorizer, held_reference_rows, held_reference_mask))
    held_reference = torch.as_tensor(embed(model, held_reference_weights, document=False).reshape(
        len(held_reference_rows), 5, -1), device=device)
    references = torch.cat((train_reference, held_reference))
    reference_mask = torch.as_tensor(np.vstack((visible, held_reference_mask)), device=device)

    source = joblib.load(args.encoder)
    if source["item_ids"] != item_ids or source["train_query_ids"]:
        raise ValueError("The lexical comparison requires a catalog-only encoder")
    report = {}
    for name, rows, answers, favorable, indexed in (
            ("same_1000_warm", [train[i] for i in warm], gold[warm], np.ones(len(warm), dtype=bool), gold),
            ("4000_mixed", valid, held_gold, warm_refs, np.r_[gold, held_gold[warm_refs]])):
        mask = review_mask(rows)
        mask[:, :3] = False
        q = tfidf.transform(review_matrix(vectorizer, rows, mask))
        query = torch.as_tensor(embed(model, q, document=False).reshape(len(rows), 5, -1), device=device)
        query_mask = torch.as_tensor(mask, device=device)
        extra = memory_candidates(query, query_mask, metadata, references, reference_mask, indexed)
        candidates, initial = lexical_candidates(source, catalog, [words(row["reviews"][3:]) for row in rows], extra)
        ref_index = np.full(len(catalog), -1, dtype=np.int32)
        ref_index[indexed] = np.arange(len(indexed))
        item_scores, memory_scores = candidate_scores(query, query_mask, candidates, metadata, references,
            reference_mask, torch.as_tensor(ref_index, device=device))
        report[name] = {"lexical_pool_only": evaluate(candidates[:, :64], initial[:, :64], item_scores[:, :64],
            memory_scores[:, :64], ref_index >= 0, answers, favorable),
            "expanded_with_review_memory": evaluate(candidates, initial, item_scores, memory_scores,
                ref_index >= 0, answers, favorable)}
        print(name, json.dumps(report[name]), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
