"""Rank unindexed products against similar candidates and the full shortlist."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from audit_ranker import validation_inputs
from catalog_history import OUT as HISTORY
from check_submission import check
from cold_cutoff import combine, cutoff_swap, evidence, fit_boundary, guard_score, validation_cases
from cold_ranking import features, model_scores, normalized
from cutoff_submission import SUBMISSION as V24_CSV
from history_refinement import SUBMISSION as V23_CSV
from main import submit
from memory_expansion import V08
from metadata_allocation import COLD_OUT, DATA, JOINT_OUT, OUT as V22, V04, prior_scores
from v04_rival_fusion import load_test_scores, read_anchors


OUT = Path("outputs/v25_candidate_graph")
SUBMISSION = Path("submission/v25_candidate_graph/2024320335_final.csv")
BATCH = 48


class CandidateGraph(nn.Module):
    def __init__(self, columns, width=72):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(columns + 1, width), nn.LayerNorm(width), nn.GELU(),
                                    nn.Dropout(.12), nn.Linear(width, width), nn.GELU())
        self.evaluate_candidate = nn.Linear(width, 1)
        self.peers = nn.Linear(width, 2*width, bias=False)
        self.compare = nn.Sequential(nn.Linear(3*width, width), nn.LayerNorm(width), nn.GELU(),
                                     nn.Dropout(.12), nn.Linear(width, 1))

    def encode_candidates(self, x, prior):
        item = self.encode(torch.cat((x, prior[..., None]), dim=-1))
        point = self.evaluate_candidate(item).squeeze(-1) + 1.5*prior
        return item, point

    def forward(self, x, prior, eligible, catalog):
        item, point = self.encode_candidates(x, prior)
        # Allow self-attention for singleton sets so the masked softmax is defined.
        diagonal = torch.eye(x.size(1), dtype=torch.bool, device=x.device)
        single = eligible.sum(1, keepdim=True) <= 1
        allowed = eligible[:, None, :] & (~diagonal | single[..., None])
        allowed |= ~eligible.any(1)[:, None, None] & diagonal
        q, k = self.peers(item).chunk(2, dim=-1)
        affinity = q @ k.transpose(1, 2) / np.sqrt(item.size(-1))
        affinity += 5*(catalog @ catalog.transpose(1, 2))
        affinity += .8*prior[:, None, :]
        nearby = affinity.masked_fill(~allowed, -torch.inf).softmax(2) @ item
        global_logits = prior.masked_fill(~eligible, -1e4)
        overall = (global_logits.softmax(1)[..., None] * item).sum(1, keepdim=True)
        delta = self.compare(torch.cat((item, item-nearby, item-overall), dim=-1)).squeeze(-1)
        return point, point + delta


def scale_inputs(x, mean, spread):
    x = (x - mean) / spread
    return np.where(np.isfinite(x), np.clip(x, -6, 6), 0.).astype(np.float32)


def rank_loss(scores, target, eligible, slots):
    available = scores.masked_fill(~eligible, -1e4)
    answer = available.gather(1, target[:, None]).squeeze(1)
    others = available.scatter(1, target[:, None], -1e4)
    boundary = others.topk(10, dim=1).values.gather(1, slots[:, None]-1).squeeze(1)
    return F.cross_entropy(available, target) + .7*F.softplus(boundary + .35 - answer).mean()


def fit_graph(x, items, allowed, gold, rank, slots, catalog, device, epochs, fold):
    torch.manual_seed(491+fold)
    rng = np.random.default_rng(491+fold)
    target = allowed & (items == gold[:, None])
    rows = target.any(1) & (allowed.sum(1) > 1) & (slots > 0)
    x, items, allowed, slots = x[rows], items[rows], allowed[rows], slots[rows]
    target = target[rows].argmax(1)
    sample = x[rng.choice(len(x), min(len(x), 512), replace=False)]
    sample = np.where(np.isfinite(sample), sample, np.nan)
    mean = np.nan_to_num(np.nanmean(sample, axis=(0, 1)), nan=0.)
    spread = np.nan_to_num(np.nanstd(sample, axis=(0, 1)), nan=1.).clip(min=.0001)
    matrix = torch.from_numpy(scale_inputs(x, mean, spread)).to(device)
    prior = torch.from_numpy(normalized(items, rank[rows], allowed).astype(np.float32)).to(device)
    items = torch.as_tensor(items, device=device, dtype=torch.long)
    allowed = torch.as_tensor(allowed, device=device)
    target = torch.as_tensor(target, device=device)
    slots = torch.as_tensor(slots, device=device, dtype=torch.long).clamp(1, 10)
    model = CandidateGraph(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.025)
    for epoch in range(epochs):
        ordering = rng.permutation(len(matrix))
        for first in range(0, len(ordering), BATCH):
            batch = torch.as_tensor(ordering[first:first+BATCH], device=device)
            point, result = model(matrix[batch], prior[batch], allowed[batch], catalog[items[batch]])
            main = rank_loss(result, target[batch], allowed[batch], slots[batch])
            raw = F.cross_entropy(point.masked_fill(~allowed[batch], -1e4), target[batch])
            loss = main + .25*raw
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        if (epoch+1) % 4 == 0:
            print(f"Graph fold {fold}, epoch {epoch+1}/{epochs}", flush=True)
    return model.eval(), mean, spread


@torch.inference_mode()
def graph_scores(model, x, items, allowed, rank, catalog, device, branch=None):
    net, mean, spread = model
    result = np.empty((2 if branch is None else 1, *items.shape), dtype=np.float32)
    prior = normalized(items, rank, allowed).astype(np.float32)
    for first in range(0, len(items), 96):
        block = slice(first, first+96)
        inputs = torch.as_tensor(scale_inputs(x[block], mean, spread), device=device)
        base = torch.as_tensor(prior[block], device=device)
        if branch == "point":
            scores = (net.encode_candidates(inputs, base)[1],)
        else:
            positions = torch.as_tensor(items[block], device=device, dtype=torch.long)
            scores = net(inputs, base, torch.as_tensor(allowed[block], device=device), catalog[positions])
            if branch == "graph":
                scores = scores[1:]
        result[:, block] = torch.stack(scores).cpu().numpy()
    return result


def run_folds(items, gold, training, rank, raw, cases, catalog, device, epochs, baseline):
    order = GroupKFold(4).split(gold, groups=gold)
    original, rival, extra = raw
    scores = {name: np.empty((2, *items.shape), dtype=np.float32) for name, *_ in cases}
    cold_anchor = next(start for name, _, start, _ in cases if name == "cold")
    for fold, (fit, held) in enumerate(order, 1):
        allowed = ~training[items[fit]]
        x = features(original[fit], rival[fit], [part[fit] for part in extra], allowed)
        if baseline:
            model = fit_boundary(x, items[fit], allowed, gold[fit], rank[fit])
        else:
            slots = (~training[cold_anchor[fit]]).sum(1)
            model = fit_graph(x, items[fit], allowed, gold[fit], rank[fit], slots, catalog, device, epochs, fold)
            net, mean, spread = model
            torch.save({"model": net.state_dict(), "mean": torch.from_numpy(mean), "spread": torch.from_numpy(spread)},
                       OUT / f"graph_fold_{fold}.pt")
        del x
        for name, known, _, _ in cases:
            mask = ~known[items[held]]
            x = features(original[held], rival[held], [part[held] for part in extra], mask)
            scores[name][:, held] = (model_scores(model, x) if baseline else
                                    graph_scores(model, x, items[held], mask, rank[held], catalog, device))
        print(f"{'v24' if baseline else 'Graph'} fold {fold}/4 scored", flush=True)
    suffix = 'v24' if baseline else 'graph'
    np.savez_compressed(OUT / f"{suffix}_oof.npz", items=items, gold=gold, **scores)


def compare(items, gold, cases):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    report = {}
    with np.load(OUT / "v24_oof.npz") as old, np.load(OUT / "graph_oof.npz") as new:
        for cache in (old, new):
            if not np.array_equal(cache["items"], items) or not np.array_equal(cache["gold"], gold):
                raise ValueError("The ranking models used different validation rows")
        for name, known, start, guard in cases:
            merit = .25*guard + .75*combine(items, known, *old[name])
            anchor = cutoff_swap(items, known, start, merit, .08, 2)
            before = (anchor == gold[:, None]).any(1) & ~known[gold]
            expected = {"main": 1441, "alternate": 1462, "cold": 2924}
            if before.sum() != expected[name]:
                raise ValueError(f"Could not reproduce v24 on {name}: {before.sum()}")
            trials = {}
            for branch, logits in zip(("point", "graph"), new[name], strict=True):
                alternative = normalized(items, logits, ~known[items])
                for weight in (.0, .20, .40, .60, .80):
                    blend = (1-weight)*merit + weight*alternative
                    for margin in (.025, .06, .12):
                        for policy in ("extra", "replace"):
                            source, cap = (anchor, 1) if policy == "extra" else (start, 2)
                            ranked = cutoff_swap(items, known, source, blend, margin, cap)
                            hit = (ranked == gold[:, None]).any(1) & ~known[gold]
                            trials[f"{branch}/{policy}/{weight}/{margin}"] = {
                                "delta": int(hit.sum()-before.sum()), "gained": int((hit & ~before).sum()),
                                "lost": int((before & ~hit).sum()),
                                "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds],
                            }
            report[name] = {"v24_unindexed_hits": int(before.sum()), "trials": trials}
            print(name, int(before.sum()), sorted(trials.items(), key=lambda t: (-t[1]["delta"], t[1]["lost"]))[:5], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def predict(tree, ids, columns, catalog, device, args):
    items, qids, test_ids, base, rivals = load_test_scores(V08)
    if not np.array_equal(test_ids, ids):
        raise ValueError("Validation and test catalog orders differ")
    with np.load(JOINT_OUT / "test_scores.npz") as joint, np.load(COLD_OUT / "test_specialist_scores.npz") as cold:
        if any(not np.array_equal(s["items"], items) or not np.array_equal(s["qids"], qids) for s in (joint, cold)):
            raise ValueError("Candidate order disagrees with the v24 caches")
        known, prior, signal = (cold[key] for key in ("known", "catalog_prior", "learned"))
        prior = prior_scores(items, joint["scores"], prior, signal, known)
    with np.load(V22 / "test_catalog_timeline.npz") as early, np.load(HISTORY / "test_scores.npz") as late:
        if any(not np.array_equal(s["items"], items) or not np.array_equal(s["qids"], qids) for s in (early, late)):
            raise ValueError("Candidate order disagrees with the timeline caches")
        guard = guard_score(items, known, prior, early["scores"], late["scores"])
    rank = .7*base + .3*rivals
    original, rival, extra = evidence("test", items, qids)
    tree_score = np.empty(items.shape, dtype=np.float32)
    graph_score = np.empty_like(tree_score)
    models = []
    for fold in range(1, 5):
        saved = torch.load(OUT / f"graph_fold_{fold}.pt", map_location="cpu", weights_only=True)
        net = CandidateGraph(columns).to(device)
        net.load_state_dict(saved["model"])
        models.append((net.eval(), saved["mean"].numpy(), saved["spread"].numpy()))
    for start in range(0, len(items), 384):
        part = slice(start, start+384)
        mask = ~known[items[part]]
        x = features(original[part], rival[part], [p[part] for p in extra], mask)
        tree_score[part] = combine(items[part], known, *model_scores(tree, x))
        prediction = np.zeros(items[part].shape, dtype=np.float32)
        for model in models:
            score = graph_scores(model, x, items[part], mask, rank[part], catalog, device, args.branch)[0]
            prediction += normalized(items[part], score, mask) / len(models)
        graph_score[part] = prediction
        if (start//384+1) % 12 == 0:
            print(f"Scored {min(start+384, len(items)):,}/{len(items):,} test queries", flush=True)
    v23 = read_anchors(V23_CSV, qids, ids)
    v24 = read_anchors(V24_CSV, qids, ids)
    merit = .25*guard + .75*tree_score
    old = cutoff_swap(items, known, v23, merit, .08, 2)
    indexed = known[v24]
    if not np.array_equal(known[old], indexed) or not np.array_equal(old[~indexed], v24[~indexed]):
        raise ValueError("Could not reproduce the v24 unindexed selections")
    source, cap = (v24, 1) if args.policy == "extra" else (v23, 2)
    adjusted = (1-args.weight)*merit + args.weight*graph_score
    reranked = cutoff_swap(items, known, source, adjusted, args.margin, cap)
    if not np.array_equal(known[reranked], indexed):
        raise ValueError("The graph changed the slot allocation")
    result = v24.copy()
    result[~indexed] = reranked[~indexed]
    if args.cache_test_merit:
        if not np.array_equal(result, read_anchors(SUBMISSION, qids, ids)):
            raise ValueError("Cannot cache scores that do not reproduce the v25 submission")
        np.savez_compressed(OUT / "test_merit.npz", items=items, qids=qids, known=known, merit=adjusted)
        print(f"Cached v25 scores for {len(result):,} test queries", flush=True)
        return
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    changes = {"queries": len(items), "changed": int((result != v24).any(1).sum()),
               "branch": args.branch, "policy": args.policy, "weight": args.weight, "margin": args.margin}
    (OUT / "prediction_changes.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
    print(changes, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--export-test", action="store_true")
    mode.add_argument("--cache-test-merit", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--branch", choices=("point", "graph"), default="point")
    parser.add_argument("--policy", choices=("extra", "replace"), default="extra")
    parser.add_argument("--weight", type=float, default=.4)
    parser.add_argument("--margin", type=float, default=.06)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    cases = list(validation_cases(items, gold))
    if args.compare:
        compare(items, gold, cases)
        return
    with np.load(V04 / "valid_features.npz") as saved:
        ids, qids = saved["item_ids"], saved["query_ids"]
    original = np.load(V04 / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rival = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    rank = .7*original + .3*rival
    device = torch.device("cuda" if torch.cuda.is_available() and not args.baseline else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    catalog = None
    if not args.baseline:
        with np.load(HISTORY / "catalog_vectors.npz") as saved:
            if not np.array_equal(saved["ids"], ids):
                raise ValueError("Catalog embeddings differ from the ranking candidates")
            catalog = torch.as_tensor(saved["vectors"], device=device)
    training = np.isin(np.arange(len(ids)), fit)
    if args.export_test or args.cache_test_merit:
        original, rival, extra = evidence("valid", items, qids)
        mask = ~training[items]
        x = features(original, rival, extra, mask)
        tree = fit_boundary(x, items, mask, gold, rank)
        columns = x.shape[-1]
        del x, original, rival, extra
        predict(tree, ids, columns, catalog, device, args)
    else:
        run_folds(items, gold, training, rank, evidence("valid", items, qids),
                  cases, catalog, device, args.epochs, args.baseline)


if __name__ == "__main__":
    main()
