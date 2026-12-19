"""Learn a common relevance score for indexed and unindexed candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from main import records, submit
from memory_expansion import DATA, OUT as MEMORY_OUT, V08, extract, fit_model, swap
from v04_rival_fusion import load_test_scores, read_anchors


OUT = Path("outputs/v16_slot_allocation")
SUBMISSION = Path("submission/v16_slot_allocation/2024320335_final.csv")


def ordered_positions(items, scores):
    return np.lexsort((items, -scores), axis=1)


def prepare(items, scores, original, evidence, pool, memory, ends, anchor, known):
    """Place review-memory features and metadata evidence on the same candidate rows."""
    order = ordered_positions(items, scores)
    ordered_scores = np.take_along_axis(scores, order, axis=1)
    top, cutoff, lower = ordered_scores[:, 0], ordered_scores[:, 9], ordered_scores[:, 24]
    spread = np.maximum(cutoff - lower, .05)
    rank = np.argsort(order, axis=1)
    is_indexed = known[items]
    mixed = np.full((*items.shape, memory.shape[1]), np.nan, dtype=np.float32)
    for i, (start, stop) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        row = pool[start:stop]
        cols = np.flatnonzero(is_indexed[i])
        selected = np.searchsorted(row, items[i, cols])
        if not np.array_equal(row[selected], items[i, cols]):
            raise ValueError("Indexed products and review evidence are misaligned")
        mixed[i, cols] = memory[start + selected]
    indexed_score = np.max(np.where(is_indexed, scores, -np.inf), axis=1, keepdims=True)
    unindexed_score = np.max(np.where(~is_indexed, scores, -np.inf), axis=1, keepdims=True)
    in_anchor = (items[:, :, None] == anchor[:, None, :]).any(2)
    rank_features = np.stack(np.broadcast_arrays(
        scores, (scores - cutoff[:, None]) / spread[:, None], (top[:, None] - scores) / spread[:, None],
        rank, is_indexed, in_anchor, known[anchor].sum(1)[:, None], spread[:, None],
        indexed_score - scores, unindexed_score - scores,
    ), axis=-1).astype(np.float32)
    rank_features[~np.isfinite(rank_features)] = np.nan
    return np.concatenate(
        (rank_features, mixed, original.astype(np.float32, copy=False), evidence.astype(np.float32, copy=False)), axis=2)


def choose(items, anchor, scores, cap, margin):
    """Allow bounded top-ten replacements with the largest estimated gain first."""
    out = anchor.copy()
    for i, (candidates, original) in enumerate(zip(items, anchor, strict=True)):
        # Membership in the original ten gets priority when scores tie.
        rank = {item: j for j, item in enumerate(candidates)}
        selected = np.array([rank[item] for item in original])
        unused = np.flatnonzero(~np.isin(candidates, original))
        sorted_add = unused[np.lexsort((candidates[unused], -scores[i, unused]))][:cap]
        sorted_drop = np.argsort(scores[i, selected], kind="stable")[:cap]
        for add, drop in zip(sorted_add, sorted_drop, strict=True):
            if scores[i, add] <= scores[i, selected[drop]] + margin:
                break
            out[i, drop] = candidates[add]
    return out


def predict_rows(model, x):
    return model.booster_.predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])


def validate(x, gold, items, pool, memory, ends, anchor, known):
    truth = items == gold[:, None]
    memory_target = pool == np.repeat(gold, np.diff(ends))
    row = np.repeat(np.arange(len(gold)), np.diff(ends))
    warm_prob = np.empty(len(pool))
    prob = np.empty(items.shape)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for i, (train, test) in enumerate(folds, start=1):
        fit = np.isin(row, train)
        held = np.isin(row, test)
        warm_model = fit_model(memory[fit], memory_target[fit])
        warm_prob[held] = warm_model.booster_.predict(memory[held])
        joint = fit_model(x[train].reshape(-1, x.shape[-1]), truth[train].ravel())
        prob[test] = predict_rows(joint, x[test])
        print(f"Completed fold {i}/4", flush=True)
    v15 = swap(pool, ends, anchor, known, warm_prob, .025, compare_all=True)
    if not (items[:, :, None] == v15[:, None, :]).any(1).all():
        raise ValueError("The validation v15 anchor has candidates outside the shortlist")
    before = (v15 == gold[:, None]).any(1)
    is_warm = known[gold]
    report = {"queries": len(gold), "v15_hits": int(before.sum()), "policies": {}}
    for cap in (1, 2, 4):
        for margin in (.0, .025, .05):
            after = choose(items, v15, prob, cap, margin)
            if cap == 4 and margin == 0:
                np.savez_compressed(OUT / "oof_anchor.npz", anchors=after, v15=v15, gold=gold, known=known,
                                    scores=prob.astype(np.float32))
            hit = (after == gold[:, None]).any(1)
            report["policies"][f"{cap}/{margin}"] = {
                "hits": int(hit.sum()), "gained": int((hit & ~before).sum()),
                "lost": int((before & ~hit).sum()),
                "indexed_delta": int(hit[is_warm].sum() - before[is_warm].sum()),
                "unindexed_delta": int(hit[~is_warm].sum() - before[~is_warm].sum()),
                "fold_deltas": [int(hit[t].sum() - before[t].sum()) for _, t in folds],
            }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


def load_inputs(action, items, query_ids):
    with np.load(Path("outputs/v04") / f"{action}_features.npz") as cached:
        if not np.array_equal(cached["items"], items.ravel()) or not np.array_equal(cached["query_ids"], query_ids):
            raise ValueError("Candidate feature rows have a different order")
        original = cached["X"].reshape(*items.shape, -1)
    with np.load(V08 / f"{action}_rivals.npz") as cached:
        if not np.array_equal(cached["items"], items.ravel()) or not np.array_equal(cached["query_ids"], query_ids):
            raise ValueError("Rival feature rows have a different order")
        evidence = cached["features"].reshape(*items.shape, -1)
    return original, evidence


def validation_data():
    source = Path("outputs/v04")
    items, gold, fit = validation_inputs(source / "valid_features.npz", DATA / "train_gold.json")
    with np.load(source / "valid_features.npz") as data:
        qids, ids = data["query_ids"], data["item_ids"]
    original, evidence = load_inputs("valid", items, qids)
    base = np.load(source / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rival = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    with np.load(MEMORY_OUT / "validation_features.npz") as data:
        pool, memory, ends, anchor, known = (data[k] for k in ("pool", "x", "ends", "anchor", "known"))
    x = prepare(items, .7 * base + .3 * rival, original, evidence, pool, memory, ends, anchor, known)
    return x, gold, items, pool, memory, ends, anchor, known, fit, ids


def predict(model, fit, ids, cap, margin):
    items, qids, score_ids, base, rivals = load_test_scores(V08)
    catalog = records(DATA / "catalog.json")
    queries = records(DATA / "test_queries.json")
    by_id = {row["item_id"]: row for row in records(DATA / "train_gold.json")}
    if (not np.array_equal(ids, score_ids) or qids.tolist() != [r["query_id"] for r in queries]
            or ids.tolist() != [r["item_id"] for r in catalog]):
        raise ValueError("Test feature order differs from catalog or queries")
    v11 = read_anchors(Path("submission/v11_review_memory/2024320335_final.csv"), qids, ids)
    v15 = read_anchors(Path("submission/v15_memory_expansion/2024320335_final.csv"), qids, ids)
    base = .7 * base + .3 * rivals
    feature_file = OUT / "test_review_evidence.npz"
    if feature_file.exists():
        with np.load(feature_file) as cached:
            if not np.array_equal(cached["qids"], qids) or not np.array_equal(cached["items"], items):
                raise ValueError("Test review cache has a different order")
            pool, memory, ends, known = (cached[k] for k in ("pool", "memory", "ends", "known"))
    else:
        indexed = np.flatnonzero(np.isin(ids, list(by_id)))
        pool, memory, ends, _, known = extract(catalog, fit, indexed, [by_id[ids[i]] for i in indexed],
                                               queries, items, base, v11, False)
        temporary = feature_file.with_name("test_review_evidence.tmp.npz")
        np.savez_compressed(temporary, qids=qids, items=items, pool=pool,
                            memory=memory.astype(np.float32), ends=ends, known=known)
        temporary.replace(feature_file)
    original, evidence = load_inputs("test", items, qids)
    scores = np.empty(items.shape, dtype=np.float32)
    for start in range(0, len(items), 512):
        chunk = slice(start, min(start + 512, len(items)))
        boundaries = ends[start:chunk.stop + 1]
        positions = slice(boundaries[0], boundaries[-1])
        x = prepare(items[chunk], base[chunk], original[chunk], evidence[chunk], pool[positions],
                    memory[positions], boundaries - boundaries[0], v11[chunk], known)
        scores[chunk] = predict_rows(model, x)
    result = choose(items, v15, scores, cap, margin)
    np.savez_compressed(OUT / "test_scores.npz", scores=scores, items=items, qids=qids)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    delta = known[result].sum(1) - known[v15].sum(1)
    report = {"queries": len(items), "changed": int((result != v15).any(1).sum()),
              "more_indexed_slots": int((delta > 0).sum()), "fewer_indexed_slots": int((delta < 0).sum())}
    (OUT / "prediction_changes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--cap", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--margin", type=float, default=.025)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x, gold, items, pool, memory, ends, anchor, known, fit, ids = validation_data()
    if args.predict:
        model = fit_model(x.reshape(-1, x.shape[-1]), (items == gold[:, None]).ravel())
        predict(model, fit, ids, args.cap, args.margin)
    else:
        validate(x, gold, items, pool, memory, ends, anchor, known)
