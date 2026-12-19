"""Match reviews to reference reviews with learned text and date attention."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from audit_ranker import validation_inputs
from candidate_graph import SUBMISSION as V25_CSV, rank_loss, scale_inputs
from catalog_history import v22_cases
from check_submission import check
from history_refinement import REVIEW_MARGIN, SUBMISSION as V23_CSV
from main import records, submit
from memory_expansion import fit_model, swap
from metadata_allocation import DATA, JOINT_OUT, OUT as V22, V04
from review_metadata_ranker import MEMORY_OUT, OUT as V21, metadata
from review_pair_history import embeddings, encoder, features
from v04_rival_fusion import read_anchors
from vote_age import OUT as VOTE_AGE, VOTE_FEATURES, vote_features, vote_profile


OUT = Path("outputs/v26_reference_attention")
SUBMISSION = Path("submission/v26_reference_attention/2024320335_final.csv")


class ReferenceMatcher(nn.Module):
    def __init__(self, columns, width=48, heads=4, use_attention=True):
        super().__init__()
        self.heads = heads
        self.use_attention = use_attention
        self.q = nn.Linear(96, width, bias=False)
        self.k = nn.Linear(96, width, bias=False)
        self.v = nn.Linear(96, width, bias=False)
        self.bias = nn.Sequential(nn.Linear(7, 24), nn.GELU(), nn.Linear(24, heads))
        self.paired = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, width))
        self.compare = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
        self.numeric = nn.Sequential(nn.Linear(columns, 64), nn.LayerNorm(64), nn.GELU(),
                                     nn.Dropout(.13), nn.Linear(64, 1))

    def forward(self, x, query, ref, q_meta, r_meta):
        numeric = self.numeric(x).squeeze(-1)
        if not self.use_attention:
            return numeric
        b, c, reviews, _ = ref.shape
        h = self.heads
        query_count = query.size(1)
        q_flat = self.q(query)
        q = q_flat.reshape(b, query_count, h, -1).transpose(1, 2)
        k = self.k(ref).reshape(b, c, reviews, h, -1).permute(0, 1, 3, 4, 2)
        v = self.v(ref).reshape(b, c, reviews, h, -1).permute(0, 1, 3, 2, 4)
        date = (q_meta[:, None, :, None, 0]-r_meta[:, :, None, :, 0]).abs()
        differences = (q_meta[:, None, :, None, 1:]-r_meta[:, :, None, :, 1:]).abs()
        cosine = torch.einsum("bqd,bcrd->bcqr", query, ref)
        pairs = torch.cat((cosine[..., None], (date/365).log1p()[..., None], (-date/90).exp()[..., None],
                           (-date/365).exp()[..., None], differences), dim=-1)
        scores = q[:, None] @ k / np.sqrt(q.size(-1)) + self.bias(pairs).permute(0, 1, 4, 2, 3)
        attention = scores.softmax(-1)
        mixed = (attention @ v).transpose(2, 3).reshape(b, c, query_count, -1)
        pair_summary = (attention.mean(2)[..., None]*self.paired(pairs)).sum(3)
        agreement = self.compare(q_flat[:, None]+mixed+pair_summary).squeeze(-1).mean(-1)
        return numeric + agreement


def indexed_views(items, gold, fit, e, meta, extra):
    with np.load(V22 / "oof_scores.npz") as saved:
        known = saved["main_known"]
        order = np.random.default_rng(437).permutation(len(gold))[:len(gold)//2]
        for name, indexed, qv, rv, path in (
            ("main", np.r_[fit, gold[order]], [3, 4], [0, 1, 2], MEMORY_OUT / "validation_features.npz"),
            ("alternate", np.r_[fit, gold[~known[gold]]], [0, 4], [1, 2, 3], V21 / "alternate_review_features.npz"),
        ):
            with np.load(path) as cache:
                pool, ends, memory = (cache[key] for key in ("pool", "ends", "x"))
            if not np.array_equal(saved[name+"_pool"], pool) or not np.array_equal(saved[name+"_ends"], ends):
                raise ValueError("Reference attention requires the original v25 review pools")
            query, q_meta = e[gold][:, qv], meta[gold][:, qv]
            ref, r_meta = e[:, rv], meta[:, rv]
            x = features(query, ref[indexed], q_meta, r_meta[indexed], indexed, pool, ends, memory, len(e), extra)
            yield name, (pool, ends, x, query, q_meta, ref, r_meta)


def rank_indexes(ends, rows):
    lengths = ends[rows+1]-ends[rows]
    columns = np.arange(max(10, lengths.max()))
    mask = columns < lengths[:, None]
    indices = np.where(mask, ends[rows, None]+columns, ends[rows, None])
    return indices, mask


def fit_attention(view, gold, train, slots, device, fold, use_attention=True):
    torch.manual_seed(270+fold)
    rng = np.random.default_rng(270+fold)
    pool, ends, x, query, q_meta, ref, r_meta = view
    index, mask = rank_indexes(ends, train)
    truth = (pool[index] == gold[train, None]) & mask
    learn = train[truth.any(1) & (slots[train] > 0)]
    take = np.isin(np.repeat(np.arange(len(gold)), np.diff(ends)), learn)
    center, spread = x[take].mean(0), x[take].std(0).clip(min=.0001)
    model = ReferenceMatcher(x.shape[1], use_attention=use_attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.025)
    ref = torch.as_tensor(ref, device=device)
    r_meta = torch.as_tensor(r_meta, device=device)
    matrix = torch.as_tensor(scale_inputs(x, center, spread), device=device)
    for epoch in range(7):
        order = rng.permutation(learn)
        for start in range(0, len(order), 40):
            batch = order[start:start+40]
            index, mask = rank_indexes(ends, batch)
            product = torch.as_tensor(pool[index], device=device)
            output = model(matrix[torch.as_tensor(index, device=device)], torch.as_tensor(query[batch], device=device),
                           ref[product], torch.as_tensor(q_meta[batch], device=device), r_meta[product])
            target = ((pool[index] == gold[batch, None]) & mask).argmax(1)
            loss = rank_loss(output, torch.as_tensor(target, device=device),
                             torch.as_tensor(mask, device=device), torch.as_tensor(slots[batch].clip(1, 10), device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
    return model.eval(), center, spread


@torch.inference_mode()
def predict_rows(model, view, rows, device):
    net, center, spread = model
    pool, ends, x, query, q_meta, ref, r_meta = view
    ref = torch.as_tensor(ref, device=device)
    r_meta = torch.as_tensor(r_meta, device=device)
    for start in range(0, len(rows), 96):
        batch = rows[start:start+96]
        index, mask = rank_indexes(ends, batch)
        product = torch.as_tensor(pool[index], device=device)
        raw = net(torch.as_tensor(scale_inputs(x[index], center, spread), device=device),
                  torch.as_tensor(query[batch], device=device), ref[product],
                  torch.as_tensor(q_meta[batch], device=device), r_meta[product])
        p = (raw/1.5).masked_fill(~torch.as_tensor(mask, device=device), -1e4).softmax(1)
        yield index[mask], p.cpu().numpy()[mask]


def validate(items, gold, views, device, use_attention=True, fitted=None):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    with np.load(V22 / "oof_catalog_timeline.npz") as cache:
        cases = v22_cases(items, gold, cache["scores"])
    row = {name: np.repeat(np.arange(len(gold)), np.diff(view[1])) for name, view in views.items()}
    pool, _, x, *_ = views["main"]
    truth = pool == gold[row["main"]]
    known, initial = cases["main"]
    slots = known[initial].sum(1)
    predictions = {name: np.empty((3, len(view[0])), dtype=np.float32) for name, view in views.items()}
    for fold, (train, held) in enumerate(folds, 1):
        learn = np.isin(row["main"], train)
        baseline = fit_model(x[learn, :-VOTE_FEATURES], truth[learn])
        boosted = fit_model(x[learn], truth[learn])
        attention = (fit_attention(views["main"], gold, train, slots, device, fold, use_attention)
                     if fitted is None else fitted[fold])
        for name, view in views.items():
            part = np.isin(row[name], held)
            predictions[name][0, part] = baseline.booster_.predict(view[2][part, :-VOTE_FEATURES])
            predictions[name][1, part] = boosted.booster_.predict(view[2][part])
            for idx, p in predict_rows(attention, view, held, device):
                predictions[name][2, idx] = p
        print(f"{'Reference attention' if use_attention else 'Numeric control'} fold {fold}/4", flush=True)
    report = {}
    proposals = {"items": items, "gold": gold}
    for name, (pool, ends, *_) in views.items():
        known, start = cases[name]
        baseline, base, neural = predictions[name]
        old = swap(pool, ends, start, known, baseline, REVIEW_MARGIN, compare_all=True)
        anchor = swap(pool, ends, old, known, base, .015, compare_all=True)
        before = (anchor == gold[:, None]).any(1) & known[gold]
        if fitted is None and before.sum() != {"main": 1718, "alternate": 1717}[name]:
            raise ValueError(f"Could not reproduce the v25 indexed selection on {name}")
        if not np.array_equal(known[anchor], known[start]):
            raise ValueError("Indexed swaps changed the reference slot allocation")
        if use_attention:
            candidate = swap(pool, ends, anchor, known, .4*base + .6*neural, .015, compare_all=True)
            for key, value in (("known", known), ("pool", pool), ("ends", ends), ("base", base),
                               ("paired", baseline), ("anchor", anchor), ("candidate", candidate)):
                proposals[f"{name}_{key}"] = value
        trials = {}
        for mode, source in (("extra", anchor), ("replace", old)):
            for weight in (0., .20, .40, .60, .80):
                score = (1-weight)*base + weight*neural
                for margin in (.008, .015, .03, .06):
                    ranked = swap(pool, ends, source, known, score, margin, compare_all=True)
                    hit = (ranked == gold[:, None]).any(1) & known[gold]
                    trials[f"{mode}/{weight}/{margin}"] = {"delta": int(hit.sum()-before.sum()),
                        "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                        "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
        report[name] = {"v25_indexed_hits": int(before.sum()), "trials": trials}
        print(name, sorted(trials.items(), key=lambda p: (-p[1]["delta"], p[1]["lost"]))[:5], flush=True)
    name = "metrics.json" if use_attention else "numeric_control.json"
    (OUT / name).write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    if use_attention:
        np.savez_compressed(OUT / "oof_proposals.npz", **proposals)


def export(attention, ids, indexed, e, meta, model_parts, extra, device, args):
    with np.load(VOTE_AGE / "test_scores.npz") as saved:
        items, qids, pool, ends, known, base = (saved[k] for k in ("items", "qids", "pool", "ends", "known", "scores"))
    with np.load(JOINT_OUT / "test_review_evidence.npz") as saved:
        for key, expected in (("items", items), ("qids", qids), ("pool", pool), ("ends", ends)):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"Reference-attention test pool disagrees on {key}")
        memory = saved["memory"]
    rows = records(DATA / "test_queries.json")
    if qids.tolist() != [row["query_id"] for row in rows] or not np.array_equal(np.sort(indexed), np.flatnonzero(known)):
        raise ValueError("Reference-attention test reviews do not match earlier models")
    query, query_meta = embeddings(rows, *model_parts), metadata(rows)
    neural = np.zeros(len(pool), dtype=np.float32)
    for offset in range(5):
        qv, rv = (offset+np.arange(2)) % 5, (offset+np.arange(3)) % 5
        ref, r_meta = e[:, rv], meta[:, rv]
        ref_on_device = torch.as_tensor(ref, device=device)
        meta_on_device = torch.as_tensor(r_meta, device=device)
        indexed_ref, indexed_meta = ref[indexed], r_meta[indexed]
        for start in range(0, len(items), 768):
            stop = min(start+768, len(items))
            rows = slice(start, stop)
            span = slice(ends[start], ends[stop])
            cut = ends[start:stop+1] - ends[start]
            q, q_meta = query[rows][:, qv], query_meta[rows][:, qv]
            x = features(q, indexed_ref, q_meta, indexed_meta, indexed, pool[span], cut, memory[span], len(e), extra)
            view = pool[span], cut, x, q, q_meta, ref_on_device, meta_on_device
            for idx, p in predict_rows(attention, view, np.arange(stop-start), device):
                neural[span.start+idx] += p / 5
        print(f"Scored reference attention view {offset+1}/5", flush=True)
    anchor = read_anchors(V25_CSV, qids, ids)
    v23 = read_anchors(V23_CSV, qids, ids)
    indexed_slots = known[anchor]
    if not np.array_equal(known[v23], indexed_slots):
        raise ValueError("The v25 slot allocation differs from v23")
    reproduced = swap(pool, ends, v23, known, base, .015, compare_all=True)
    if not np.array_equal(reproduced[indexed_slots], anchor[indexed_slots]):
        raise ValueError("Could not reproduce indexed v25 predictions")
    source = anchor.copy()
    if args.policy == "replace":
        source[indexed_slots] = v23[indexed_slots]
    result = swap(pool, ends, source, known, (1-args.weight)*base + args.weight*neural, args.margin, compare_all=True)
    if not np.array_equal(known[result], indexed_slots) or not np.array_equal(result[~indexed_slots], anchor[~indexed_slots]):
        raise ValueError("Reference attention changed an unindexed slot")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    changes = {"queries": len(result), "changed": int((result != anchor).any(1).sum()),
               "policy": args.policy, "weight": args.weight, "margin": args.margin}
    (OUT / "prediction_changes.json").write_text(json.dumps(changes, indent=2)+"\n", encoding="utf8")
    print(changes, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-test", action="store_true")
    mode.add_argument("--numeric-control", action="store_true")
    parser.add_argument("--policy", choices=("extra", "replace"), default="extra")
    parser.add_argument("--weight", type=float, default=.6)
    parser.add_argument("--margin", type=float, default=.015)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    labeled = records(DATA / "train_gold.json")
    lookup = {item: i for i, item in enumerate(ids)}
    indexed = np.array([lookup[row["item_id"]] for row in labeled])
    model_parts = encoder(fit)
    e = np.zeros((len(ids), 5, 96), dtype=np.float32)
    meta = np.zeros((len(ids), 5, 4), dtype=np.float32)
    e[indexed], meta[indexed] = embeddings(labeled, *model_parts), metadata(labeled)
    profile = vote_profile(meta[fit])

    def extra(query, ref, row, index):
        return vote_features(profile, query, ref, row, index)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    views = dict(indexed_views(items, gold, fit, e, meta, extra))
    if args.export_test:
        with np.load(V22 / "oof_scores.npz") as saved:
            slots = saved["main_known"][saved["main_anchor"]].sum(1)
        attention = fit_attention(views["main"], gold, np.arange(len(gold)), slots, device, fold=0)
        export(attention, ids, indexed, e, meta, model_parts, extra, device, args)
    else:
        validate(items, gold, views, device, use_attention=not args.numeric_control)


if __name__ == "__main__":
    main()
