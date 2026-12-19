"""Fine-tune a compact contextual bi-encoder entirely on local DATA304 pairs."""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from main import catalog_texts, load_encoder, queries, records, submit, top, words
from score_graph import save_graph


BASE_MODEL = "google/bert_uncased_L-4_H-512_A-8"
REVISION = "606e4d55252882ac25ba1f1d1a182075830f5a90"
REVIEW_TOKENS = 26
DOC_TOKENS = 96


class ContextEncoder(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.projection = nn.Linear(bert.config.hidden_size, 256, bias=False)

    def forward(self, ids):
        mask = ids.ne(0)
        hidden = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(self.projection(pooled).float(), dim=-1)


def pack_reviews(tokenizer, rows):
    texts = [words(review) for row in rows for review in row["reviews"]]
    encoded = tokenizer(texts, add_special_tokens=False, truncation=True,
        max_length=REVIEW_TOKENS, verbose=False)["input_ids"]
    width = 1 + 5 * (REVIEW_TOKENS + 1)
    matrix = np.full((len(rows), width), tokenizer.pad_token_id, dtype=np.int32)
    for i in range(len(rows)):
        ids = [tokenizer.cls_token_id]
        for review in encoded[5 * i:5 * i + 5]:
            ids.extend(review)
            ids.append(tokenizer.sep_token_id)
        matrix[i, :len(ids)] = ids
    return matrix


def pack_documents(tokenizer, rows):
    texts = [" [SEP] ".join(words(row.get(field))
        for field in ("title", "store", "features", "description")) for row in rows]
    return tokenizer(texts, truncation=True, max_length=DOC_TOKENS,
        padding="max_length", return_tensors="np")["input_ids"].astype(np.int32)


def encode(model, matrix, device, batch=96):
    model.eval()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(matrix), batch):
            ids = torch.as_tensor(matrix[i:i + batch], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                vectors.append(model(ids).cpu().numpy())
    return np.concatenate(vectors)


def mine_negatives(checkpoint, catalog, train, lookup, gold, allowed=None):
    from neural import encode as sparse_encode

    state, docs = load_encoder(checkpoint, catalog, train, lookup)
    counts = state["vectorizer"].transform(queries(train))
    reviews = state["tfidf"].transform(counts).tocsr()
    q = sparse_encode(state["model"], reviews)
    d = sparse_encode(state["model"], docs)
    allowed = np.arange(len(d)) if allowed is None else np.unique(allowed)
    references = d[allowed]
    positions = np.searchsorted(allowed, gold)
    if np.any(positions >= len(allowed)) or not np.array_equal(allowed[positions], gold):
        raise ValueError("Gold product missing from negative-mining catalog")
    results = []
    for i in range(0, len(gold), 128):
        scores = q[i:i + 128] @ references.T
        scores[np.arange(len(scores)), positions[i:i + len(scores)]] = -np.inf
        results.append(allowed[top(scores, 6)])
    return np.vstack(results)


def train_model(model, review_ids, doc_ids, gold, negatives, args, device, train_ids):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    rng = np.random.default_rng(42)
    steps = args.epochs * ((len(gold) + args.batch_size - 1) // args.batch_size)

    def schedule(step):
        return min(1, (step + 1) / max(1, steps // 12), (steps - step) / max(1, steps // 2))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(gold))
        losses = []
        for i in range(0, len(order), args.batch_size):
            batch = order[i:i + args.batch_size]
            positives = gold[batch]
            chosen = positives if negatives is None else np.r_[positives, negatives[batch, epoch % negatives.shape[1]]]
            candidates = np.unique(chosen)
            target = torch.tensor(np.searchsorted(candidates, positives), device=device)
            review = torch.as_tensor(review_ids[batch], dtype=torch.long, device=device)
            product = torch.as_tensor(doc_ids[candidates], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                q = model(review)
                d = model(product)
            scores = q @ d.T / .05
            loss = F.cross_entropy(scores, target)
            if len(np.unique(positives)) == len(positives):
                reverse_targets = torch.arange(len(batch), device=device)
                loss = .75 * loss + .25 * F.cross_entropy(scores[:, target].T, reverse_targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            if len(losses) % 100 == 0:
                print(f"epoch {epoch + 1}: {i + len(batch)}/{len(order)} pairs, loss={np.mean(losses[-100:]):.4f}", flush=True)
        print(f"epoch {epoch + 1}/{args.epochs}: loss={np.mean(losses):.4f}", flush=True)
        target = args.out / "context_model.pt"
        temp = target.with_suffix(".tmp")
        torch.save({"weights": model.state_dict(), "training_queries": train_ids,
            "base_model": BASE_MODEL, "revision": REVISION, "epochs": epoch + 1}, temp)
        temp.replace(target)


def retrieve(model, review, product, device, limit):
    d = torch.from_numpy(encode(model, product, device)).to(device)
    print(f"Encoded {len(product)} catalog products", flush=True)
    q = torch.from_numpy(encode(model, review, device)).to(device)
    scored = []
    for start in range(0, len(q), 128):
        scores = q[start:start + 128] @ d.T
        values, indices = torch.topk(scores, min(limit, len(d)), dim=1)
        scored.extend(zip(indices.cpu().numpy(), values.cpu().numpy()))
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("action", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "cache" / "bert")
    parser.add_argument("--mining-encoder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--candidates", type=int, default=240)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run contextual.py in the CUDA PyTorch environment")
    device = torch.device("cuda")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)

    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    if args.action == "validate":
        train_idx, held_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
            .split(labeled, groups=[row["item_id"] for row in labeled]))
        train, target = [labeled[i] for i in train_idx], [labeled[i] for i in held_idx]
    else:
        train, target = labeled, records(args.data / "test_queries.json")
    item_ids = np.asarray([row["item_id"] for row in catalog])
    lookup = {item: i for i, item in enumerate(item_ids)}
    query_ids = [row["query_id"] for row in target]
    train_ids = [row["query_id"] for row in train]
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    options = {"revision": REVISION, "cache_dir": str(args.cache), "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, **options)
    if tokenizer.pad_token_id != 0:
        raise ValueError("Tokenizer must use zero for padding")
    if args.checkpoint:
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if set(state["training_queries"]) != set(train_ids) or state["revision"] != REVISION:
            raise ValueError("Context checkpoint training split or base revision differs")
        bert = AutoModel.from_config(AutoConfig.from_pretrained(BASE_MODEL, **options), add_pooling_layer=False)
        model = ContextEncoder(bert)
        model.load_state_dict(state["weights"])
    else:
        bert = AutoModel.from_pretrained(BASE_MODEL, **options, add_pooling_layer=False, use_safetensors=False)
        model = ContextEncoder(bert)
    model.to(device)
    product = pack_documents(tokenizer, catalog)
    if not args.checkpoint:
        gold = np.asarray([lookup[row["item_id"]] for row in train])
        negatives = None
        if args.mining_encoder:
            print("Mining difficult candidates from the existing LTR model", flush=True)
            negatives = mine_negatives(args.mining_encoder, catalog, train, lookup, gold)
        print(f"Training contextual encoder on {len(train)} labeled pairs", flush=True)
        train_model(model, pack_reviews(tokenizer, train), product, gold, negatives, args, device, train_ids)
    scores = retrieve(model, pack_reviews(tokenizer, target), product, device, args.candidates)
    save_graph(args.out / "graph.npz", query_ids, item_ids, scores)
    predictions = item_ids[np.vstack([indices[:10] for indices, _ in scores])]
    if args.action == "validate":
        answers = np.asarray([row["item_id"] for row in target])
        hits = (predictions == answers[:, None]).any(axis=1)
        coverage = sum(int(lookup[answer] in indices) for answer, (indices, _) in zip(answers, scores))
        metrics = {"recall_at_10": float(hits.mean()), "hits": int(hits.sum()),
            "target_size": len(hits), "candidate_hits": coverage, "checkpoint_revision": REVISION}
        print(json.dumps(metrics), flush=True)
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        with (args.out / "validation_context.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "gold", "hit", "top10"])
            writer.writerows(zip(query_ids, answers, hits, map(" ".join, predictions)))
    else:
        submit(None, args.out / "predictions_context.csv", query_ids, predictions)


if __name__ == "__main__":
    main()
