"""Fine-tune a token-level cross-encoder on candidate-specific review excerpts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from audit_ranker import validation_inputs
from candidate_graph import OUT as V25
from catalog_history import OUT as HISTORY
from cold_cutoff import cutoff_swap
from cold_ranking import normalized
from cross_ranker import REVISION, tokenize
from field_attention import OUT as FIELDS
from main import records, words
from metadata_allocation import DATA, OUT as V22, V04
from review_pair_history import embeddings, encoder
from slot_rebalance import SUBMISSION as V29_CSV, cross_choice, mixture, slot_cases
from v04_rival_fusion import read_anchors


OUT = Path("outputs/v30_evidence_cross_encoder")
CHECKPOINT = Path("cache/minilm/models--cross-encoder--ms-marco-MiniLM-L6-v2/snapshots") / REVISION
REVIEW_TOKENS = 144
TITLE_TOKENS = 32
DOC_TOKENS = 48
WINDOW = 14
PAIR_TOKENS = 128


def packed_tokens(tokenizer, texts, width):
    result = np.full((len(texts), width), tokenizer.pad_token_id, dtype=np.int32)
    for first in range(0, len(texts), 4096):
        rows = tokenize(tokenizer, texts[first:first+4096], width)
        for i, tokens in enumerate(rows, first):
            result[i, :len(tokens)] = tokens
    return result


def pack_catalog(tokenizer, catalog):
    title = packed_tokens(tokenizer, [words(p["title"]) for p in catalog], TITLE_TOKENS)
    context = [" ".join((words(p["title"]), words(p["store"]), words(p["features"])[:440],
                         words(p["description"])[:300])) for p in catalog]
    docs = packed_tokens(tokenizer, context, DOC_TOKENS)
    unique = [np.unique(tokens) for tokens in title]
    frequency = np.bincount(np.concatenate(unique), minlength=len(tokenizer))
    idf = np.log1p(len(catalog)/(1+frequency)).astype(np.float32)
    idf[(frequency > .15*len(catalog)) | (frequency == 0)] = 0.
    idf[tokenizer.all_special_ids] = 0.
    return title, docs, idf


def pack_reviews(tokenizer, rows):
    text = [words(review) for row in rows for review in row["reviews"]]
    return packed_tokens(tokenizer, text, REVIEW_TOKENS).reshape(len(rows), 5, REVIEW_TOKENS)


def pair_inputs(tokenizer, reviews, titles, documents, idf, query, product, device):
    """Select one high-IDF excerpt independently from each of the five reviews."""
    terms = reviews[query]
    matches_title = (terms[..., None] == titles[product, None, None, :]).any(-1)
    evidence = idf[terms]*matches_title
    cumsum = np.pad(evidence, ((0, 0), (0, 0), (1, 0))).cumsum(-1)
    best = (cumsum[..., WINDOW:] - cumsum[..., :-WINDOW]).argmax(-1)
    selected = np.take_along_axis(terms, best[..., None]+np.arange(WINDOW), axis=2)
    pair = np.full((len(query), PAIR_TOKENS), tokenizer.pad_token_id, dtype=np.int32)
    pair[:, 0] = tokenizer.cls_token_id
    length = 1+5*(WINDOW+1)
    view = pair[:, 1:length].reshape(len(query), 5, WINDOW+1)
    view[:, :, :WINDOW] = selected
    view[:, :, WINDOW] = tokenizer.sep_token_id
    pair[:, length:length+DOC_TOKENS] = documents[product]
    pair[:, length+DOC_TOKENS] = tokenizer.sep_token_id
    tokens = torch.as_tensor(pair, device=device, dtype=torch.long)
    segments = torch.zeros_like(tokens)
    segments[:, length:] = 1
    return {"input_ids": tokens, "token_type_ids": segments, "attention_mask": tokens.ne(tokenizer.pad_token_id)}


@torch.inference_mode()
def mine(fit, fit_rows, device):
    with np.load(FIELDS / "catalog_fields.npz") as saved:
        fields = torch.as_tensor(saved["vectors"], device=device)
    with np.load(HISTORY / "catalog_vectors.npz") as saved:
        variants = torch.as_tensor(saved["vectors"], device=device)
    model_parts = encoder(fit)
    review = embeddings(fit_rows, *model_parts)
    query = F.normalize(torch.as_tensor(review.mean(1), device=device), dim=-1)
    desc = F.normalize(.65*fields[:, 0]+.25*fields[:, 2]+.10*fields[:, 3], dim=-1)
    dense, family = [], []
    for first in range(0, len(fit), 128):
        section = slice(first, first+128)
        positive = torch.as_tensor(fit[section], device=device)
        similarities = query[section] @ desc.T
        similarities.scatter_(1, positive[:, None], -torch.inf)
        dense.append(similarities.topk(24, dim=1).indices.cpu().numpy())
        relatives = variants[positive] @ variants.T
        relatives.scatter_(1, positive[:, None], -torch.inf)
        family.append(relatives.topk(12, dim=1).indices.cpu().numpy())
    return np.vstack(dense), np.vstack(family)


def fit_cross(model, tokenizer, review, title, docs, idf, gold, dense, family, device, args):
    model.bert.embeddings.requires_grad_(False)
    for layer in model.bert.encoder.layer[:3]:
        layer.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-5, weight_decay=.012)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = np.random.default_rng(735)
    width = 40
    model.train()
    for epoch in range(args.epochs):
        order = rng.permutation(len(gold))[:args.train_rows]
        losses = []
        for start in range(0, len(order), width):
            rows = order[start:start+width]
            near = dense[rows, rng.integers(0, 12, len(rows))]
            variant = family[rows, rng.integers(0, family.shape[1], len(rows))]
            variant = np.where(variant == near, dense[rows, -1], variant)
            candidate = np.column_stack((gold[rows], near, variant))
            inputs = pair_inputs(tokenizer, review, title, docs, idf, np.repeat(rows, 3), candidate.ravel(), device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs).logits.reshape(len(rows), 3)
            loss = F.cross_entropy(logits.float(), torch.zeros(len(rows), device=device, dtype=torch.long))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach().item())
            if (len(losses) % 50) == 0:
                print(f"Cross-encoder epoch {epoch+1}: {start+len(rows):,}/{len(order):,} queries, loss {np.mean(losses[-50:]):.3f}", flush=True)
    torch.save({"state": model.state_dict(), "fit": torch.as_tensor(gold)}, OUT / "minilm.pt")


def anchors_for_validation(items, gold):
    with np.load(V22 / "oof_scores.npz") as saved:
        for name, (known, start, cold, warm) in slot_cases(items, gold):
            primary = saved[name+"_joint"].astype(np.float32)
            ordinal = mixture(items, known, primary, cold, warm)
            indexed = known[items]
            probability = (.25*primary+.75*ordinal)*np.where(indexed, 1.5, 1.)
            positions = items[:, :, None] == start[:, None, :]
            add, drop, gap = cross_choice(indexed, positions.any(2), probability, cold, warm, .012, .02, 0.)
            changed = np.flatnonzero(gap > .006)
            anchor = start.copy()
            anchor[changed, positions[changed, drop[changed]].argmax(1)] = items[changed, add[changed]]
            if (anchor == gold[:, None]).any(1).sum() != {"main": 3211, "alternate": 3215}[name]:
                raise ValueError("Could not reproduce the v29 validation reference")
            yield name, (known, anchor, cold)


def candidate_mask(items, known, anchor, merit, width):
    cold = ~known[items]
    inside = (items[:, :, None] == anchor[:, None, :]).any(2)
    add = np.argsort(-np.where(cold & ~inside, merit, -np.inf), axis=1)[:, :width]
    selected = np.zeros_like(cold)
    np.put_along_axis(selected, add, True, axis=1)
    return ((selected & np.isfinite(merit)) | inside) & cold


def test_inputs():
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(V25 / "test_merit.npz") as saved:
        items, qids, known, merit = (saved[k] for k in ("items", "qids", "known", "merit"))
    anchor = read_anchors(V29_CSV, qids, ids)
    return ids, items, qids, known, merit, anchor


@torch.inference_mode()
def score_pairs(model, tokenizer, review, title, docs, idf, items, selected, device):
    model.eval()
    rows, columns = np.nonzero(selected)
    result = np.full(items.shape, -20., dtype=np.float32)
    for start in range(0, len(rows), 128):
        batch = slice(start, start+128)
        q, d = rows[batch], columns[batch]
        data = pair_inputs(tokenizer, review, title, docs, idf, q, items[q, d], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            result[q, d] = model(**data).logits[:, 0].float().cpu().numpy()
        if (start//128+1) % 100 == 0:
            print(f"Scored {min(start+128, len(rows)):,}/{len(rows):,} review-product pairs", flush=True)
    return result


def compare(items, gold, cases, selected, raw, output=OUT / "metrics.json", *, keep_first=0):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    report = {}
    for name, (known, anchor, merit) in cases.items():
        before = (anchor == gold[:, None]).any(1)
        allowed = selected & ~known[items]
        protected = anchor[:, :keep_first]
        allowed &= ~(items[:, :, None] == protected[:, None, :]).any(2)
        cross = normalized(items, raw[name] if isinstance(raw, dict) else raw, allowed)
        trials = {}
        for weight in (.25, .50, .75, 1.):
            blend = np.where(allowed, (1-weight)*merit+weight*cross, -1e4)
            for margin in (.04, .10, .18):
                for cap in (1, 2, 3):
                    revised = cutoff_swap(items, known, anchor[:, keep_first:], blend, margin, cap)
                    hit = (revised == gold[:, None]).any(1) | (protected == gold[:, None]).any(1)
                    trials[f"{weight}/{margin}/{cap}"] = {"delta": int(hit.sum()-before.sum()),
                        "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                        "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
        report[name] = {"v29_hits": int(before.sum()), "trials": trials}
        print(name, sorted(trials.items(), key=lambda pair: (-pair[1]["delta"], pair[1]["lost"]))[:6], flush=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-rows", type=int, default=12_000)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score-test", action="store_true")
    args = parser.parse_args()
    if args.score_test and not args.resume:
        parser.error("--score-test requires --resume to use the fitted checkpoint")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(735)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True,
                                                                use_safetensors=True).to(device)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids, qids = saved["item_ids"], saved["query_ids"]
    catalog = records(DATA / "catalog.json")
    if ids.tolist() != [row["item_id"] for row in catalog]:
        raise ValueError("Catalog order is not aligned with v29")
    labeled = records(DATA / "train_gold.json")
    by_item = {row["item_id"]: row for row in labeled}
    by_query = {row["query_id"]: row for row in labeled}
    title, docs, idf = pack_catalog(tokenizer, catalog)
    if args.resume:
        saved = torch.load(OUT / "minilm.pt", map_location="cpu", weights_only=True)
        if not np.array_equal(saved["fit"].numpy(), fit):
            raise ValueError("The cross-encoder checkpoint uses a different training split")
        model.load_state_dict(saved["state"])
    else:
        training = [by_item[ids[i]] for i in fit]
        training_reviews = pack_reviews(tokenizer, training)
        dense, family = mine(fit, training, device)
        print(f"Mined hard negatives for {len(fit):,} labeled products", flush=True)
        if args.epochs:
            fit_cross(model, tokenizer, training_reviews, title, docs, idf, fit, dense, family, device, args)
    if args.score_test:
        test_ids, items, qids, known, merit, anchor = test_inputs()
        if not np.array_equal(test_ids, ids):
            raise ValueError("Test and validation catalog indices differ")
        test_rows = {row["query_id"]: row for row in records(DATA / "test_queries.json")}
        review = pack_reviews(tokenizer, [test_rows[qid] for qid in qids])
        selected = candidate_mask(items, known, anchor, merit, args.width)
        raw = score_pairs(model, tokenizer, review, title, docs, idf, items, selected, device)
        np.savez_compressed(OUT / "test_scores.npz", items=items, qids=qids, selected=selected, scores=raw)
        print(f"Scored {selected.sum():,} test pairs", flush=True)
        return

    review = pack_reviews(tokenizer, [by_query[qid] for qid in qids])
    cases = dict(anchors_for_validation(items, gold))
    selected = np.logical_or.reduce([candidate_mask(items, known, anchor, merit, args.width)
                                     for known, anchor, merit in cases.values()])
    raw = score_pairs(model, tokenizer, review, title, docs, idf, items, selected, device)
    np.savez_compressed(OUT / "valid_scores.npz", items=items, gold=gold, selected=selected, scores=raw)
    compare(items, gold, cases, selected, raw)


if __name__ == "__main__":
    main()
