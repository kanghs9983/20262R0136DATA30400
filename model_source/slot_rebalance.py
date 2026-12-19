"""Compare both kinds of candidates with the current review and catalog evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from candidate_graph import OUT as V25
from calibrated_recovery import calibrate
from catalog_history import OUT as HISTORY
from check_submission import check
from cold_cutoff import evidence
from main import records, submit
from metadata_allocation import DATA, OUT as V22, V04
from reference_attention import OUT as REF
from review_metadata_ranker import MEMORY_OUT, OUT as V21, align_scores, metadata, metadata_features
from spec_conflicts import OUT as SPEC, SUBMISSION as V28_CSV, comparisons, rerank, validation_anchors
from v04_rival_fusion import read_anchors
from vote_age import OUT as VOTES


OUT = Path("outputs/v29_slot_rebalance")
SUBMISSION = Path("submission/v29_slot_rebalance/2024320335_final.csv")


def reference_block(items, known, pool, ends, memory, extra):
    indexed = known[items]
    rows, columns = np.nonzero(indexed)
    size = len(known)
    pool_keys = size*np.repeat(np.arange(len(items), dtype=np.int64), np.diff(ends))+pool
    keys = size*rows.astype(np.int64)+items[rows, columns]
    offsets = np.searchsorted(pool_keys, keys)
    if np.any(offsets >= len(pool)) or not np.array_equal(pool_keys[offsets], keys):
        raise ValueError("Candidate and reference evidence order differs")
    shape = (*items.shape, memory.shape[1]+extra.shape[1])
    result = np.full(shape, np.nan, dtype=np.float32)
    result[rows, columns] = np.column_stack((memory[offsets], extra[offsets]))
    return result


def join_features(items, known, original, reference):
    # Relative signals compare each candidate against the strongest evidence in its group.
    eligible = known[items]
    dates_and_text = reference[:, :, [0, 3, 6, 14, 15, 17, 22, 23, 25, 26]]
    warmth = np.nan_to_num(dates_and_text, nan=0.)
    warm_best = np.where(eligible[..., None], warmth, -np.inf).max(1)
    warm_best[~eligible.any(1)] = 0.
    reference_gap = np.where(eligible[..., None], warmth-warm_best[:, None], np.nan)
    old = original[:, :, :12]
    cold_best = np.where(~eligible[..., None], old, -np.inf).max(1)
    cold_best[eligible.all(1)] = 0.
    groups = np.concatenate((warm_best, cold_best, eligible.sum(1, keepdims=True)), axis=1)
    context = np.broadcast_to(groups[:, None], (*items.shape, groups.shape[1]))
    return np.concatenate((original, eligible[..., None], reference, reference_gap, context), axis=2, dtype=np.float32)


def fit_joint(train_x, items, gold, known, raw):
    matrices, labels = [], []
    target = items == gold[:, None]
    for x, membership in zip(train_x, known, strict=True):
        indexed = membership[items]
        warm_similarity = x[:, :, raw.shape[-1]+1]
        date_signal = x[:, :, raw.shape[-1]+1+23]
        priority = raw[:, :, 0]
        common_rank = (-priority).argsort(1).argsort(1)
        warm_rank = np.where(indexed, -(warm_similarity+.15*date_signal), np.inf).argsort(1).argsort(1)
        cold_rank = np.where(~indexed, -priority, np.inf).argsort(1).argsort(1)
        keep = (common_rank < 40) | (indexed & (warm_rank < 28)) | (~indexed & (cold_rank < 32)) | target
        matrices.append(x[keep])
        labels.append(target[keep])
    return LGBMClassifier(n_estimators=170, learning_rate=.043, num_leaves=23, min_child_samples=65,
        reg_lambda=12, colsample_bytree=.83, max_bin=127, random_state=2909, verbosity=-1, n_jobs=6).fit(
        np.concatenate(matrices), np.concatenate(labels))


def scores(model, x):
    return model.booster_.predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2]).astype(np.float32)


def mixture(items, known, probability, cold, warm):
    indexed = known[items]
    return calibrate(items, calibrate(items, probability, cold, ~indexed), warm, indexed)


def cross_choice(indexed, inside, probability, cold, warm, floor, warm_limit, cold_limit):
    row = np.arange(len(indexed))
    alternatives = []
    for group in (False, True):
        incoming = ~inside & (indexed == group)
        outgoing = inside & (indexed != group)
        if group:
            incoming &= warm >= floor
            outgoing &= cold <= -cold_limit
        else:
            outgoing &= warm <= warm_limit
        add = np.where(incoming, probability, -np.inf).argmax(1)
        drop = np.where(outgoing, probability, np.inf).argmin(1)
        viable = incoming[row, add] & outgoing[row, drop]
        gap = np.where(viable, probability[row, add]-probability[row, drop], -np.inf)
        alternatives.append((add, drop, gap))
    choose_warm = alternatives[1][2] > alternatives[0][2]
    return tuple(np.where(choose_warm, alternatives[1][i], alternatives[0][i]) for i in range(3))


def slot_cases(items, gold):
    with np.load(SPEC / "valid_variant_signals.npz") as saved:
        if not np.array_equal(saved["items"], items):
            raise ValueError("Specification evidence used a different shortlist")
        claims = saved["signals"]
    with np.load(HISTORY / "catalog_vectors.npz") as saved:
        vectors = saved["vectors"]
    with np.load(REF / "oof_proposals.npz") as ref:
        for name, known, anchor, cold in validation_anchors(items, gold):
            if name == "cold":
                continue
            anchor = rerank(anchor, comparisons(items, known, anchor, cold, claims, vectors), 1, .72, .15, allow_missing=True)
            if (anchor == gold[:, None]).any(1).sum() != {"main": 3192, "alternate": 3203}[name]:
                raise ValueError("Could not reproduce the v28 validation results")
            warm = align_scores(items, known, ref[name+"_pool"], ref[name+"_ends"], ref[name+"_base"])
            yield name, (known, anchor, cold, warm)


def legacy_compare(items, gold, cases, folds):
    report = {}
    with np.load(V22 / "oof_scores.npz") as saved:
        for name, (known, anchor, cold, warm) in cases.items():
            before = (anchor == gold[:, None]).any(1)
            indexed = known[items]
            inside = (items[:, :, None] == anchor[:, None, :]).any(2)
            primary = saved[name+"_joint"].astype(np.float32)
            ordinal = mixture(items, known, primary, cold, warm)
            trials = {}
            for weight in (.50, .75, 1.):
                for scale in (1., 1.20, 1.50):
                    merged = ((1-weight)*primary+weight*ordinal)*np.where(indexed, scale, 1.)
                    for floor in (.004, .008, .012, .016):
                        for warm_limit, cold_limit in ((1., 0.), (.02, 0.), (.012, 0.), (1., .12),
                                                        (.02, .12), (.012, .12), (.02, .22)):
                            add, drop, gap = cross_choice(indexed, inside, merged, cold, warm, floor, warm_limit, cold_limit)
                            row = np.arange(len(items))
                            next_hit = (items[row, add] == gold) | (before & (items[row, drop] != gold))
                            for margin in (.003, .006, .01):
                                change = gap > margin
                                hit = np.where(change, next_hit, before)
                                trials[f"{weight}/{scale}/{floor}/{warm_limit}/{cold_limit}/{margin}"] = {
                                    "delta": int(hit.sum()-before.sum()), "changes": int(change.sum()),
                                    "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                                    "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds],
                                }
            report[name] = {"v28_hits": int(before.sum()), "trials": trials}
            print(name, sorted(trials.items(), key=lambda pair: (-pair[1]["delta"], pair[1]["lost"]))[:5], flush=True)
    (OUT / "legacy_metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def selection(items, known, anchor, probability, support, margin, limit, direction="cross", floor=.0):
    indexed = known[items]
    positions = items[:, :, None] == anchor[:, None, :]
    inside = positions.any(2)
    outside = ~inside
    result = anchor.copy()
    rows = np.arange(len(items))
    for _ in range(limit):
        options = []
        for add_known, drop_known in ((False, True), (True, False), (False, False), (True, True)):
            cross = add_known != drop_known
            if (direction == "cross" and not cross) or (direction == "within" and cross):
                continue
            allowed = outside & (indexed == add_known)
            replaceable = inside & (indexed == drop_known)
            add = np.where(allowed, probability, -np.inf).argmax(1)
            drop = np.where(replaceable, probability, np.inf).argmin(1)
            take = allowed[rows, add] & replaceable[rows, drop]
            if add_known:
                take &= support[rows, add] >= floor
            gap = np.where(take, probability[rows, add]-probability[rows, drop], -np.inf)
            options.append((add, drop, gap))
        picked = np.argmax([option[2] for option in options], axis=0)
        add, drop, gap = (np.stack([option[j] for option in options])[picked, rows] for j in range(3))
        change = rows[gap > margin]
        result[change, positions[change, drop[change]].argmax(1)] = items[change, add[change]]
        inside[change, drop[change]] = False
        outside[change, add[change]] = False
    return result


def compare(items, gold, cases, predictions, folds):
    report = {}
    for name, (known, anchor, cold, warm) in cases.items():
        before = (anchor == gold[:, None]).any(1)
        primary = predictions[name]
        active = known[items]
        ordinal = mixture(items, known, primary, cold, warm)
        trials = {}
        for weight in (0., .30, .60):
            for scale in (.85, 1., 1.15):
                probability = ((1-weight)*primary + weight*ordinal)*np.where(active, scale, 1.)
                for direction in ("cross", "all", "within"):
                    for margin in (.006, .012, .025, .045):
                        for limit in (1, 2, 3):
                            ranked = selection(items, known, anchor, probability, warm, margin, limit, direction, .005)
                            hit = (ranked == gold[:, None]).any(1)
                            trials[f"{weight}/{scale}/{direction}/{margin}/{limit}"] = {
                                "delta": int(hit.sum()-before.sum()), "changes": int((ranked != anchor).any(1).sum()),
                                "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                                "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds],
                            }
        report[name] = {"v28_hits": int(before.sum()), "trials": trials}
        print(name, sorted(trials.items(), key=lambda p: (-p[1]["delta"], p[1]["lost"]))[:5], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def validation_data():
    items, gold, _ = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as source:
        ids, qids = source["item_ids"], source["query_ids"]
    original, rival, extra = evidence("valid", items, qids)
    raw = np.concatenate((original, rival, *extra), axis=2, dtype=np.float32)
    del original, rival, extra
    labeled = records(DATA / "train_gold.json")
    lookup = {product: i for i, product in enumerate(ids)}
    meta = np.zeros((len(ids), 5, 4), dtype=np.float32)
    values = metadata(labeled)
    meta[[lookup[row["item_id"]] for row in labeled]] = values
    by_query = {row["query_id"]: i for i, row in enumerate(labeled)}
    query = values[[by_query[qid] for qid in qids]]
    cases, found = dict(slot_cases(items, gold)), {}
    with np.load(REF / "oof_proposals.npz") as ref:
        for name, (known, _, _, _) in cases.items():
            path = (MEMORY_OUT / "validation_features.npz" if name == "main" else
                    V21 / "alternate_review_features.npz")
            with np.load(path) as saved:
                pool, ends, memory = (saved[k] for k in ("pool", "ends", "x"))
            if not np.array_equal(pool, ref[name+"_pool"]) or not np.array_equal(ends, ref[name+"_ends"]):
                raise ValueError("Review features and previous scores differ")
            selected = np.flatnonzero(known)
            qv, rv = ([3, 4], [0, 1, 2]) if name == "main" else ([0, 4], [1, 2, 3])
            temporal = metadata_features(query[:, qv], meta[selected][:, rv], selected, pool, ends, len(ids))
            found[name] = join_features(items, known, raw, reference_block(items, known, pool, ends, memory, temporal))
    return items, gold, raw, cases, found


def legacy_export(args):
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(V25 / "test_merit.npz") as saved:
        items, qids, known, cold = (saved[name] for name in ("items", "qids", "known", "merit"))
    with np.load(V22 / "test_joint_scores.npz") as joint, np.load(VOTES / "test_scores.npz") as votes:
        for cache in (joint, votes):
            if any(not np.array_equal(cache[key], expected) for key, expected in
                   (("items", items), ("qids", qids), ("known", known))):
                raise ValueError("The test candidates differ between the allocation caches")
        primary = joint["scores"].astype(np.float32)
        warm = align_scores(items, known, votes["pool"], votes["ends"], votes["scores"])
    anchor = read_anchors(V28_CSV, qids, ids)
    indexed = known[items]
    ordinal = mixture(items, known, primary, cold, warm)
    probability = ((1-args.weight)*primary + args.weight*ordinal)*np.where(indexed, args.scale, 1.)
    positions = items[:, :, None] == anchor[:, None, :]
    add, drop, gap = cross_choice(indexed, positions.any(2), probability, cold, warm,
                                  args.warm_floor, args.warm_limit, args.cold_limit)
    change = np.flatnonzero(gap > args.margin)
    result = anchor.copy()
    result[change, positions[change, drop[change]].argmax(1)] = items[change, add[change]]
    delta = known[result].sum(1)-known[anchor].sum(1)
    if np.any(np.abs(delta[change]) != 1):
        raise ValueError("Allocation must switch exactly one slot for each changed query")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    report = {"queries": len(result), "changes": len(change), "more_indexed": int((delta>0).sum()),
              "more_unindexed": int((delta<0).sum()), "weight": args.weight, "scale": args.scale,
              "warm_floor": args.warm_floor, "warm_limit": args.warm_limit, "cold_limit": args.cold_limit,
              "margin": args.margin}
    (OUT / "prediction_changes.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-existing", action="store_true")
    mode.add_argument("--export-test", action="store_true")
    parser.add_argument("--weight", type=float, default=.75)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--warm-floor", type=float, default=.012)
    parser.add_argument("--warm-limit", type=float, default=1.)
    parser.add_argument("--cold-limit", type=float, default=0.)
    parser.add_argument("--margin", type=float, default=.003)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.export_test:
        legacy_export(args)
        return
    if args.compare_existing:
        items, gold, _ = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
        folds = list(GroupKFold(4).split(gold, groups=gold))
        legacy_compare(items, gold, dict(slot_cases(items, gold)), folds)
        return
    items, gold, raw, cases, found = validation_data()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    known = [cases[name][0] for name in found]
    predictions = {name: np.empty(items.shape, dtype=np.float32) for name in found}
    for fold, (train, held) in enumerate(folds, 1):
        model = fit_joint([x[train] for x in found.values()], items[train], gold[train], known, raw[train])
        for name, x in found.items():
            predictions[name][held] = scores(model, x[held])
        print(f"Reallocation fold {fold}/4", flush=True)
    np.savez_compressed(OUT / "oof_scores.npz", items=items, gold=gold, **predictions)
    compare(items, gold, cases, predictions, folds)


if __name__ == "__main__":
    main()
