"""Match individual reviews to catalog fields with a compact cross-attention ranker."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from audit_ranker import validation_inputs
from candidate_graph import OUT as V25, rank_loss, scale_inputs
from cold_cutoff import combine, cutoff_swap, evidence, validation_cases
from cold_ranking import features, normalized
from main import records, words
from memory_expansion import V08
from metadata_allocation import DATA, V04
from review_pair_history import embeddings, encoder
from review_retrieval import embed


OUT = Path("outputs/v26_field_attention")
FIELDS = (("title", 400), ("store", 180), ("features", 1400), ("description", 1000))
BRANCHES = ("numeric", "attention", "combined", "cosine")
BATCH = 24


class ReviewFieldRanker(nn.Module):
    """A review attention block followed by review-to-field cross-attention."""

    def __init__(self, columns, dimension=96, width=48, heads=4):
        super().__init__()
        self.heads = heads
        self.review = nn.Sequential(nn.Linear(dimension, width), nn.LayerNorm(width))
        self.product = nn.Sequential(nn.Linear(dimension, width), nn.LayerNorm(width))
        self.field_type = nn.Parameter(torch.zeros(len(FIELDS), width))
        self.review_context = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2*width,
            dropout=.10, activation="gelu", batch_first=True, norm_first=True)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.attended = nn.LayerNorm(width)
        self.match = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(.12), nn.Linear(width, 1))
        self.numeric = nn.Sequential(nn.Linear(columns+1, 72), nn.LayerNorm(72), nn.GELU(),
                                     nn.Dropout(.12), nn.Linear(72, 1))

    def forward(self, x, prior, reviews, fields, visible):
        q = self.review_context(self.review(reviews))
        product = self.product(fields) + self.field_type
        width = q.size(-1)
        h = self.heads
        keys = self.key(product).unflatten(-1, (h, width//h)).permute(0, 1, 3, 4, 2)
        values = self.value(product).unflatten(-1, (h, width//h)).permute(0, 1, 3, 2, 4)
        queries = self.query(q).unflatten(-1, (h, width//h)).permute(0, 2, 1, 3)
        cosine = torch.einsum("bqd,bcfd->bcqf", reviews, fields)
        mask = visible | (~visible.any(-1, keepdim=True) & (torch.arange(len(FIELDS), device=x.device) == 0))
        logits = queries[:, None] @ keys / np.sqrt(width//h) + 4*cosine[:, :, None]
        attention = logits.masked_fill(~mask[:, :, None, None, :], -1e4).softmax(-1)
        context = (attention @ values).transpose(2, 3).reshape(*x.shape[:2], reviews.size(1), width)
        match = self.match(self.attended(q[:, None] + context)).squeeze(-1)
        direct = cosine.masked_fill(~mask[:, :, None], -1.).amax(-1)
        cosine_score = .7*direct.mean(-1) + .3*direct.amax(-1)
        text = .65*match.mean(-1) + .35*match.amax(-1) + 3*cosine_score
        numeric = self.numeric(torch.cat((x, prior[..., None]), -1)).squeeze(-1) + 1.5*prior
        return numeric, text, numeric+text, cosine_score


def fit_model(x, items, allowed, gold, rank, slots, queries, fields, visible, device, epochs, fold):
    torch.manual_seed(814+fold)
    rng = np.random.default_rng(814+fold)
    truth = allowed & (items == gold[:, None])
    selected = truth.any(1) & (allowed.sum(1) > 1) & (slots > 0)
    items, allowed = items[selected], allowed[selected]
    data = x[selected]
    sample = data[rng.choice(len(data), min(len(data), 512), replace=False)]
    sample = np.where(np.isfinite(sample), sample, np.nan)
    center = np.nan_to_num(np.nanmean(sample, axis=(0, 1)), nan=0.)
    spread = np.nan_to_num(np.nanstd(sample, axis=(0, 1)), nan=1.).clip(min=.0001)
    matrix = torch.as_tensor(scale_inputs(data, center, spread), device=device)
    prior = torch.as_tensor(normalized(items, rank[selected], allowed), device=device, dtype=torch.float32)
    ids = torch.as_tensor(items, device=device, dtype=torch.long)
    query = torch.as_tensor(queries[selected], device=device)
    mask = torch.as_tensor(allowed, device=device)
    target = torch.as_tensor(truth[selected].argmax(1), device=device)
    cutoff = torch.as_tensor(slots[selected], device=device, dtype=torch.long).clamp(1, 10)
    model = ReviewFieldRanker(matrix.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.025)
    for epoch in range(epochs):
        order = rng.permutation(len(matrix))
        for start in range(0, len(order), BATCH):
            batch = torch.as_tensor(order[start:start+BATCH], device=device)
            product = ids[batch]
            numeric, text, combined, _ = model(matrix[batch], prior[batch], query[batch], fields[product], visible[product])
            loss = rank_loss(combined, target[batch], mask[batch], cutoff[batch])
            loss += .25*rank_loss(text, target[batch], mask[batch], cutoff[batch])
            loss += .15*F.cross_entropy(numeric.masked_fill(~mask[batch], -1e4), target[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        if (epoch+1) % 4 == 0:
            print(f"Field attention fold {fold}, epoch {epoch+1}/{epochs}", flush=True)
    return model.eval(), center, spread


@torch.inference_mode()
def score(model, x, items, allowed, rank, queries, fields, visible, device):
    net, center, spread = model
    prior = normalized(items, rank, allowed).astype(np.float32)
    result = np.empty((len(BRANCHES), *items.shape), dtype=np.float32)
    for first in range(0, len(items), BATCH*2):
        batch = slice(first, first+BATCH*2)
        index = torch.as_tensor(items[batch], device=device, dtype=torch.long)
        values = torch.as_tensor(scale_inputs(x[batch], center, spread), device=device)
        raw = net(values, torch.as_tensor(prior[batch], device=device),
                  torch.as_tensor(queries[batch], device=device), fields[index], visible[index])
        result[:, batch] = torch.stack(raw).cpu().numpy()
    return result


def field_vectors(ids, model_parts):
    path = OUT / "catalog_fields.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["ids"], ids):
                raise ValueError("Catalog field vectors have different IDs")
            return saved["vectors"], saved["visible"]
    catalog = records(DATA / "catalog.json")
    if ids.tolist() != [row["item_id"] for row in catalog]:
        raise ValueError("Catalog fields do not match the candidate catalog")
    model, tfidf, vectorizer = model_parts
    vectors, visible = [], []
    for field, length in FIELDS:
        text = [words(row[field])[:length].strip() for row in catalog]
        visible.append(np.asarray([bool(value) for value in text]))
        matrix = tfidf.transform(vectorizer.transform(text))
        vectors.append(embed(model, matrix, document=True))
        print(f"Encoded {len(catalog):,} {field} fields", flush=True)
    vectors, visible = np.stack(vectors, axis=1), np.stack(visible, axis=1)
    np.savez_compressed(path, ids=ids, vectors=vectors, visible=visible)
    return vectors, visible


def query_vectors(qids, model_parts):
    path = OUT / "valid_reviews.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["qids"], qids):
                raise ValueError("Review vectors have different IDs")
            return saved["vectors"]
    by_query = {row["query_id"]: row for row in records(DATA / "train_gold.json")}
    rows = [by_query[qid] for qid in qids]
    vectors = embeddings(rows, *model_parts)
    np.savez_compressed(path, qids=qids, vectors=vectors)
    return vectors


def v25_cases(items, gold):
    with np.load(V25 / "v24_oof.npz") as tree, np.load(V25 / "graph_oof.npz") as graph:
        for source in (tree, graph):
            if not np.array_equal(source["items"], items) or not np.array_equal(source["gold"], gold):
                raise ValueError("v25 used different products or candidates")
        expected = {"main": 1460, "alternate": 1471, "cold": 2958}
        for name, known, start, guard in validation_cases(items, gold):
            tree_merit = .25*guard + .75*combine(items, known, *tree[name])
            v24 = cutoff_swap(items, known, start, tree_merit, .08, 2)
            point = normalized(items, graph[name][0], ~known[items])
            merit = .60*tree_merit + .40*point
            v25 = cutoff_swap(items, known, v24, merit, .06, 1)
            hits = (v25 == gold[:, None]).any(1) & ~known[gold]
            if hits.sum() != expected[name]:
                raise ValueError(f"Could not reproduce v25 on {name}")
            yield name, known, start, v24, v25, merit


def train_folds(items, gold, training, rank, raw, cases, queries, fields, visible, device, epochs):
    scores = {name: np.empty((len(BRANCHES), *items.shape), dtype=np.float32) for name, *_ in cases}
    original, rival, extra = raw
    cold = next(start for name, _, start, *_ in cases if name == "cold")
    for fold, (fit, held) in enumerate(GroupKFold(4).split(gold, groups=gold), 1):
        mask = ~training[items[fit]]
        x = features(original[fit], rival[fit], [part[fit] for part in extra], mask)
        slots = (~training[cold[fit]]).sum(1)
        model = fit_model(x, items[fit], mask, gold[fit], rank[fit], slots, queries[fit],
                          fields, visible, device, epochs, fold)
        del x
        net, center, spread = model
        torch.save({"model": net.state_dict(), "center": torch.from_numpy(center), "spread": torch.from_numpy(spread)},
                   OUT / f"field_fold_{fold}.pt")
        for name, known, *_ in cases:
            allowed = ~known[items[held]]
            x = features(original[held], rival[held], [part[held] for part in extra], allowed)
            scores[name][:, held] = score(model, x, items[held], allowed, rank[held], queries[held], fields, visible, device)
        print(f"Field attention fold {fold}/4 scored", flush=True)
    np.savez_compressed(OUT / "oof.npz", items=items, gold=gold, **scores)


def compare(items, gold, cases):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    report = {}
    with np.load(OUT / "oof.npz") as saved:
        if not np.array_equal(saved["items"], items) or not np.array_equal(saved["gold"], gold):
            raise ValueError("Cross-attention used a different validation shortlist")
        for name, known, _, v24, anchor, merit in cases:
            before = (anchor == gold[:, None]).any(1) & ~known[gold]
            trials = {}
            for branch, logits in zip(BRANCHES, saved[name], strict=True):
                alternative = normalized(items, logits, ~known[items])
                for weight in (0., .20, .40, .60):
                    blend = (1-weight)*merit + weight*alternative
                    for margin in (.025, .06, .12):
                        for policy, start in (("extra", anchor), ("replace", v24)):
                            ranked = cutoff_swap(items, known, start, blend, margin, 1)
                            hit = (ranked == gold[:, None]).any(1) & ~known[gold]
                            trials[f"{branch}/{policy}/{weight}/{margin}"] = {
                                "delta": int(hit.sum()-before.sum()), "gained": int((hit & ~before).sum()),
                                "lost": int((before & ~hit).sum()),
                                "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds],
                            }
            report[name] = {"v25_unindexed_hits": int(before.sum()), "trials": trials}
            print(name, int(before.sum()), sorted(trials.items(), key=lambda p: (-p[1]["delta"], p[1]["lost"]))[:6], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    if args.compare:
        compare(items, gold, list(v25_cases(items, gold)))
        return
    with np.load(V04 / "valid_features.npz") as saved:
        ids, qids = saved["item_ids"], saved["query_ids"]
    model_parts = encoder(fit)
    fields, visible = field_vectors(ids, model_parts)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    fields = torch.as_tensor(fields, device=device)
    visible = torch.as_tensor(visible, device=device)
    queries = query_vectors(qids, model_parts)
    if args.prepare:
        return
    left = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    right = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    rank = .7*left+.3*right
    cases = list(v25_cases(items, gold))
    train_folds(items, gold, np.isin(np.arange(len(ids)), fit), rank, evidence("valid", items, qids),
                cases, queries, fields, visible, device, args.epochs)
    compare(items, gold, cases)


if __name__ == "__main__":
    main()
