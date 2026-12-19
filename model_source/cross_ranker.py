"""Jointly score product metadata and evidence selected from the five reviews."""
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from contextual import mine_negatives
from main import records, submit, words
from score_graph import competitive_weights, load_graph, mix_graphs, save_graph


BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
DOC_TOKENS = 38
REVIEW_WINDOW = 16
PAIR_TOKENS = 128


def tokenize(tokenizer, texts, limit):
    return tokenizer(texts, add_special_tokens=False, max_length=limit, truncation=True,
        return_attention_mask=False, verbose=False)["input_ids"]


def documents(tokenizer, catalog):
    titles = tokenize(tokenizer, [words(item["title"]) for item in catalog], 30)
    tags = tokenize(tokenizer, [" ".join(words(item.get(key))
        for key in ("store", "features", "description")) for item in catalog], DOC_TOKENS)
    df = np.bincount([token for title in titles for token in set(title)], minlength=len(tokenizer))
    idf = np.log1p(len(catalog) / (1 + df)).astype(np.float32)
    idf[df > .20 * len(catalog)] = 0
    for token in tokenizer.all_special_ids:
        idf[token] = 0
    packed = [(title + tag)[:DOC_TOKENS] for title, tag in zip(titles, tags)]
    return packed, titles, idf


def evidence(tokenizer, queries, anchors, titles, idf):
    reviews = tokenize(tokenizer, [words(review) for row in queries for review in row["reviews"]], 224)
    packed = []
    for i, nearby in enumerate(anchors):
        hints = {token for idx in nearby for token in titles[idx]}
        text = []
        for tokens in reviews[5 * i:5 * i + 5]:
            last = max(0, len(tokens) - REVIEW_WINDOW)
            starts = list(range(0, last, 8)) + [last]
            scores = [sum(float(idf[t]) for t in sorted(set(tokens[start:start + REVIEW_WINDOW]) & hints))
                for start in starts]
            best = starts[int(np.argmax(scores))]
            text.extend(tokens[best:best + REVIEW_WINDOW])
            text.append(tokenizer.sep_token_id)
        packed.append(text)
    return packed


def pair_inputs(tokenizer, reviews, products, query_indices, product_indices, device):
    ids = np.full((len(query_indices), PAIR_TOKENS), tokenizer.pad_token_id, dtype=np.int32)
    segments = np.zeros_like(ids)
    for j, (review, product) in enumerate(zip(query_indices, product_indices)):
        product_ids, review_ids = products[product], reviews[review]
        before_review = len(product_ids) + 2
        end = before_review + len(review_ids)
        ids[j, 0] = tokenizer.cls_token_id
        ids[j, 1:before_review - 1] = product_ids
        ids[j, before_review - 1] = tokenizer.sep_token_id
        ids[j, before_review:end] = review_ids
        segments[j, before_review:end] = 1
    tensor = torch.as_tensor(ids, device=device, dtype=torch.long)
    return {"input_ids": tensor, "attention_mask": tensor.ne(tokenizer.pad_token_id),
        "token_type_ids": torch.as_tensor(segments, device=device, dtype=torch.long)}


def train_cross(model, tokenizer, review_ids, products, gold, negatives, args, device, dtype, training_ids):
    # Freeze the token embedding table and lower layers for the 4 GB GPU.
    model.bert.embeddings.requires_grad_(False)
    for layer in model.bert.encoder.layer[:3]:
        layer.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    rng = np.random.default_rng(42)
    batches = (len(gold) + args.group_batch - 1) // args.group_batch
    model.train()
    for epoch in range(args.epochs):
        order = rng.permutation(len(gold))
        losses = []
        for start in range(0, len(order), args.group_batch):
            rows = order[start:start + args.group_batch]
            hard = negatives[rows, rng.integers(0, 3, size=len(rows))]
            other = negatives[rows, rng.integers(3, negatives.shape[1], size=len(rows))]
            candidates = np.column_stack([gold[rows], hard, other])
            inputs = pair_inputs(tokenizer, review_ids, products, np.repeat(rows, 3), candidates.ravel(), device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits.reshape(-1, 3)
            target = torch.zeros(len(rows), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits.float(), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            if len(losses) % 100 == 0:
                print(f"epoch {epoch + 1}: {len(losses)}/{batches} batches, loss={np.mean(losses[-100:]):.4f}", flush=True)
        print(f"epoch {epoch + 1}: mean loss={np.mean(losses):.4f}", flush=True)
        temp = args.out / "cross_model.tmp"
        torch.save({"weights": model.state_dict(), "train_query_ids": training_ids,
            "revision": REVISION, "epoch": epoch + 1}, temp)
        temp.replace(args.out / "cross_model.pt")


def score_cross(model, tokenizer, review_ids, products, shortlist, device, dtype, batch_size):
    model.eval()
    row_numbers = np.repeat(np.arange(len(shortlist)), [len(row) for row in shortlist])
    item_numbers = np.concatenate(shortlist)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(row_numbers), batch_size):
            end = start + batch_size
            inputs = pair_inputs(tokenizer, review_ids, products,
                row_numbers[start:end], item_numbers[start:end], device)
            with torch.autocast("cuda", dtype=dtype):
                scores.append(model(**inputs).logits[:, 0].float().cpu().numpy())
            if len(scores) % 250 == 0:
                print(f"Scored {min(end, len(row_numbers)):,}/{len(row_numbers):,} candidates", flush=True)
    splits = np.cumsum([len(row) for row in shortlist[:-1]])
    return np.split(np.concatenate(scores), splits)


def rerank(candidates, candidate_weights, cross_scores, strength):
    output = []
    for items, weights, cross in zip(candidates, candidate_weights, cross_scores):
        logits = np.log(np.maximum(weights, 1e-12))
        lower, median, upper = np.quantile(cross, [.25, .50, .75])
        adjusted = np.clip((cross - median) / max(.5, (upper - lower) / 1.349), -4., 4.)
        logits[:len(cross)] += strength * adjusted
        output.append(items[np.lexsort((items, -logits))[:10]])
    return np.vstack(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("action", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--graphs", type=Path, default=root / "outputs" / "v02")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "cache" / "minilm")
    parser.add_argument("--mining-encoder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--shortlist", type=int, default=96)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--validation-remainder", type=int, default=0,
        help="Evaluate the complement of a prior --eval-limit sample")
    parser.add_argument("--group-batch", type=int, default=20)
    parser.add_argument("--score-batch", type=int, default=128)
    parser.add_argument("--blend", type=float, default=.65)
    args = parser.parse_args()
    if args.epochs < 0 or args.shortlist < 10 or min(args.group_batch, args.score_batch) < 1:
        parser.error("Require nonnegative epochs, shortlist >= 10, and positive batch sizes")
    if args.epochs and (not args.mining_encoder or args.checkpoint):
        parser.error("Training requires --mining-encoder and starts from the public checkpoint")
    if min(args.eval_limit, args.validation_remainder) < 0 or (args.eval_limit and args.validation_remainder):
        parser.error("Choose one nonnegative sample or remainder size")
    if args.action == "predict" and (args.eval_limit or args.validation_remainder):
        parser.error("Sample selection is available only for validation")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch environment is required")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = records(args.data / "catalog.json")
    labeled = records(args.data / "train_gold.json")
    lookup = {row["item_id"]: i for i, row in enumerate(catalog)}
    if args.action == "validate":
        fit, held = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
            .split(labeled, groups=[row["item_id"] for row in labeled]))
        train, target = [labeled[i] for i in fit], [labeled[i] for i in held]
        suffix = "valid"
    else:
        train, target = labeled, records(args.data / "test_queries.json")
        suffix = "test"
    train_ids = [row["query_id"] for row in train]
    target_ids = [row["query_id"] for row in target]

    def aligned_graph(source):
        query_ids, item_ids, scores = load_graph(args.graphs / f"{source}_{suffix}" / "graph.npz")
        if query_ids.tolist() != target_ids or item_ids.tolist() != list(lookup):
            raise ValueError(f"Score graph IDs differ for {source}")
        return scores

    base = mix_graphs(aligned_graph("rerank"), aligned_graph("hybrid"), aligned_graph("context"), .45)
    base_weights = competitive_weights(base, .2)
    indices = np.arange(len(target))
    if args.eval_limit and args.eval_limit < len(target):
        indices = np.sort(np.random.default_rng(400).choice(indices, args.eval_limit, replace=False))
    if args.validation_remainder:
        if args.validation_remainder >= len(target):
            raise ValueError("The excluded sample must be smaller than the validation split")
        sample = np.random.default_rng(400).choice(indices, args.validation_remainder, replace=False)
        indices = np.setdiff1d(indices, sample)
    selected = [target[i] for i in indices]
    selected_ids = [row["query_id"] for row in selected]
    candidates, weights = [], []
    for i in indices:
        start, end = base.indptr[i:i + 2]
        ids, scores = base.indices[start:end], base_weights[start:end]
        order = np.lexsort((ids, -scores))
        candidates.append(ids[order])
        weights.append(scores[order])
    shortlist = [row[:args.shortlist] for row in candidates]
    print(f"Cross-encoding {len(selected):,} queries, up to {args.shortlist} candidates each", flush=True)

    config = {"revision": REVISION, "cache_dir": str(args.cache), "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, **config)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, use_safetensors=True, **config)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        if checkpoint["revision"] != REVISION or set(checkpoint["train_query_ids"]) != set(train_ids):
            raise ValueError("Checkpoint was trained from a different data split or base revision")
        model.load_state_dict(checkpoint["weights"])
    model.to(device)
    products, titles, idf = documents(tokenizer, catalog)
    if args.epochs:
        gold = np.asarray([lookup[row["item_id"]] for row in train])
        negatives = mine_negatives(args.mining_encoder, catalog, train, lookup, gold)
        reviews = evidence(tokenizer, train, negatives, titles, idf)
        print(f"Fine-tuning on {len(train):,} labeled queries", flush=True)
        train_cross(model, tokenizer, reviews, products, gold, negatives, args, device, dtype, train_ids)
    reviews = evidence(tokenizer, selected, [row[:12] for row in candidates], titles, idf)
    raw = score_cross(model, tokenizer, reviews, products, shortlist, device, dtype, args.score_batch)
    save_graph(args.out / "cross_scores.npz", selected_ids, list(lookup), list(zip(shortlist, raw)))
    item_ids = np.asarray(list(lookup))
    prediction = item_ids[rerank(candidates, weights, raw, args.blend)]

    if args.action == "predict":
        submit(None, args.out / "predictions_cross.csv", selected_ids, prediction)
        return
    gold = np.asarray([row["item_id"] for row in selected])
    coverage = sum(int(lookup[item] in row) for item, row in zip(gold, shortlist)) / len(gold)
    scores = {}
    for strength in sorted({0., .25, .45, .65, 1., args.blend}):
        hits = (item_ids[rerank(candidates, weights, raw, strength)] == gold[:, None]).any(axis=1)
        scores[str(strength)] = float(hits.mean())
    metrics = {"queries": len(selected), "shortlist_recall": coverage, "recall_at_10_by_blend": scores}
    print(json.dumps(metrics), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.out / "validation_cross.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id", "gold", "hit", "top10"])
        writer.writerows(zip(selected_ids, gold, (prediction == gold[:, None]).any(axis=1), map(" ".join, prediction)))


if __name__ == "__main__":
    main()
