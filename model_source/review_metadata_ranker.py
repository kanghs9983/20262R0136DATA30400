"""Compare reference-review dates and other supplied metadata within indexed slots."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from calibrated_recovery import COLD_OUT, DATA, JOINT_OUT, OUT as V18, SUBMISSION as V18_CSV, V04
from calibrated_recovery import calibrate, indexed_rate, recover, warm_strength
from check_submission import check
from cold_ranking import normalized
from main import records, submit
from memory_expansion import OUT as MEMORY_OUT, extract, fit_model, swap
from slot_allocation import load_inputs, predict_rows, prepare
from v04_rival_fusion import rank_unseen, read_anchors


OUT = Path("outputs/v21_review_metadata")
SUBMISSION = Path("submission/v21_review_metadata/2024320335_final.csv")
DAY_MS = 86_400_000


def metadata(rows):
    return np.array([[(review["timestamp"] / DAY_MS, review["rating"],
                       np.log1p(review["helpful_vote"]), review["verified_purchase"])
                      for review in row["reviews"]] for row in rows], dtype=np.float32)


def temporal_context(query, reference, pool, row, ref_index):
    """Collect product-level overlap and pairwise review metadata statistics."""
    indexed = ref_index[pool]
    if (indexed < 0).any():
        raise ValueError("A review reference was not indexed")
    output = np.empty((len(pool), 21), dtype=np.float32)
    for start in range(0, len(pool), 16384):
        stop = min(start+16384, len(pool))
        ids = indexed[start:stop]
        a, b = query[row[start:stop]], reference[ids]
        qt, rt = a[:, :, 0], b[:, :, 0]
        distance = np.abs(qt[:, :, None]-rt[:, None, :])
        earliest, latest = rt.min(1), rt.max(1)
        q_first, q_last = qt.min(1), qt.max(1)
        outside = np.maximum(np.maximum(earliest[:, None]-qt, qt-latest[:, None]), 0)
        overlap = np.maximum(np.minimum(q_last, latest) - np.maximum(q_first, earliest), 0)
        extent = np.maximum(np.maximum(q_last, latest) - np.minimum(q_first, earliest), 1)
        dates = [
            np.log1p(np.abs(qt.mean(1) - rt.mean(1))),
            np.log1p(np.abs(q_first-earliest)), np.log1p(np.abs(q_last-latest)),
            np.log1p(outside.mean(1)), overlap/extent,
            np.log1p(q_last-q_first), np.log1p(latest-earliest),
        ]
        for bandwidth in (90, 365, 1095):
            kernel = np.exp(-distance/bandwidth)
            dates.append(kernel.mean((1, 2)))
            dates.append(kernel.max(2).mean(1))
        other = []
        for col in (1, 2, 3):
            difference = np.abs(a[:, :, col, None]-b[:, None, :, col])
            other.append(difference.mean((1, 2)))
            other.append(np.abs(a[:, :, col].mean(1) - b[:, :, col].mean(1)))
        other += [a[:, :, 1].std(1), a[:, :, 2].mean(1)]
        output[start:stop] = np.column_stack(dates + other)
    return output


def metadata_features(query, reference, indexed, pool, ends, size):
    ref_index = np.full(size, -1, dtype=np.int32)
    ref_index[indexed] = np.arange(len(indexed))
    row = np.repeat(np.arange(len(query)), np.diff(ends))
    return temporal_context(query, reference, pool, row, ref_index)


def align_scores(items, known, pool, ends, probabilities):
    aligned = np.zeros(items.shape, dtype=np.float32)
    for i, (start, stop) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        candidates = pool[start:stop]
        columns = np.flatnonzero(known[items[i]])
        at = np.searchsorted(candidates, items[i, columns])
        if not np.array_equal(candidates[at], items[i, columns]):
            raise ValueError("A shortlisted indexed entry has no reference features")
        aligned[i, columns] = probabilities[start+at]
    return aligned


def select(items, anchors, probabilities, prior, known, weight, margin, cap):
    output = anchors.copy()
    matches = items[:, :, None] == anchors[:, None, :]
    if not matches.any(1).all():
        raise ValueError("The v18 anchor differs from the shortlist")
    indexed = known[items]
    inside = indexed & matches.any(2)
    outside = indexed & ~inside
    score = (1-weight)*prior + weight*probabilities
    rows = np.arange(len(items))
    for _ in range(cap):
        add = np.where(outside, score, -np.inf).argmax(1)
        drop = np.where(inside, score, np.inf).argmin(1)
        acceptable = outside[rows, add] & inside[rows, drop]
        acceptable &= score[rows, add] > score[rows, drop] + margin
        chosen = rows[acceptable]
        slots = matches[chosen, drop[chosen]].argmax(1)
        output[chosen, slots] = items[chosen, add[chosen]]
        outside[chosen, add[chosen]] = False
        inside[chosen, drop[chosen]] = False
    if not np.array_equal(output[~known[anchors]], anchors[~known[anchors]]):
        raise ValueError("A v18 unindexed position was modified")
    return output


def baseline(items, gold, odds, prior, signal, known, start, folds):
    report = json.loads((V18/"adaptive_metrics.json").read_text(encoding="utf8"))
    anchor = start.copy()
    for (_, held), rate in zip(folds, report["mixed"]["estimated_indexed_rates"], strict=True):
        anchor[held] = recover(items[held], start[held], known, odds[held], prior[held], signal[held], rate)[0]
    if (anchor == gold[:, None]).any(1).sum() != report["mixed"]["hits"]:
        raise ValueError("Could not reproduce v18 on the mixed split")
    return anchor


def validation():
    items, gold, fit = validation_inputs(V04/"valid_features.npz", DATA/"train_gold.json")
    with np.load(V04/"valid_features.npz") as source:
        ids, qids = source["item_ids"], source["query_ids"]
    with np.load(JOINT_OUT/"oof_anchor.npz") as source:
        known, odds, initial = source["known"], source["scores"], source["v15"]
    with np.load(COLD_OUT/"oof_scores.npz") as source:
        if not np.array_equal(items, source["items"]):
            raise ValueError("Validation shortlist mismatch")
        prior, signal = source["base"], source["mixed_signal"]
    folds = list(GroupKFold(4).split(gold, groups=gold))
    anchor = baseline(items, gold, odds, prior, signal, known, initial, folds)
    rows = records(DATA/"train_gold.json")
    by_item = {row["item_id"]: row for row in rows}
    by_query = {row["query_id"]: row for row in rows}
    held = [by_query[qid] for qid in qids]
    indexed = np.r_[fit, gold[np.random.default_rng(437).permutation(len(gold))[:len(gold)//2]]]
    if not np.array_equal(np.flatnonzero(known), np.sort(indexed)):
        raise ValueError("Reference split is not aligned with v18")
    refs = [by_item[ids[i]] for i in indexed]
    with np.load(MEMORY_OUT/"validation_features.npz") as source:
        pool, x, ends, target = (source[k] for k in ("pool","x","ends","target"))
    extra = metadata_features(metadata(held)[:, 3:], metadata(refs)[:, :3], indexed, pool, ends, len(ids))
    unindexed = ~known[items]
    score = .5*odds + .5*calibrate(items, odds, .65*normalized(items,prior,unindexed)+.35*signal, unindexed)
    return items, gold, ids, known, anchor, score, pool, x, ends, target, extra, folds


def score_validation(items, gold, known, anchor, score, pool, x, ends, target, extra, folds):
    row = np.repeat(np.arange(len(gold)), np.diff(ends))
    before = (anchor == gold[:, None]).any(1)
    report = {"queries": len(gold), "v18_hits": int(before.sum()), "trials": {}}
    for name, added in (("review_only", extra[:, :0]), ("review_and_date", extra[:, :13]),
                        ("all_metadata", extra)):
        features = np.column_stack((x, added))
        prob = np.empty(len(x), dtype=np.float32)
        for train, held in folds:
            selected, out = np.isin(row, train), np.isin(row, held)
            prob[out] = fit_model(features[selected], target[selected]).booster_.predict(features[out])
        aligned = align_scores(items, known, pool, ends, prob)
        report["trials"][name] = {}
        for weight in (.35, .65, 1.):
            for margin in (.005, .015, .03, .06):
                for cap in (1, 2):
                    ranked = select(items, anchor, aligned, score, known, weight, margin, cap)
                    hit = (ranked == gold[:, None]).any(1)
                    report["trials"][name][f"{weight}/{margin}/{cap}"] = {
                        "hits": int(hit.sum()), "gained": int((hit & ~before).sum()),
                        "lost": int((before & ~hit).sum()), "folds": [
                            int(hit[t].sum()-before[t].sum()) for _,t in folds],
                        "changed": int((ranked != anchor).any(1).sum())}
        print(name, sorted(report["trials"][name].items(), key=lambda r: (-r[1]["hits"], r[1]["lost"]))[:4], flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def alternate_check(items, gold, ids, primary_known, pool, x, ends, target, extra, folds, args):
    """Evaluate on complementary indexed products and a different review partition."""
    with np.load(V04/"valid_features.npz") as src:
        qids = src["query_ids"]
    with np.load(COLD_OUT/"oof_scores.npz") as src:
        prior, specialist = src["base"], src["mixed_signal"]
    with np.load(JOINT_OUT/"oof_anchor.npz") as src:
        primary_scores = src["scores"]
    _, _, fit = validation_inputs(V04/"valid_features.npz", DATA/"train_gold.json")
    source = primary_known[gold]
    fit_scores = warm_strength(items, primary_scores, primary_known)
    v04 = np.load(V04/"oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rival = np.load(Path("outputs/v08/oof_rank_scores_ensemble_relative_rivals.npy")).reshape(items.shape)
    base = .7*v04 + .3*rival
    anchors = np.take_along_axis(items, np.lexsort((items,-v04),axis=1)[:,:10],axis=1)
    anchors = rank_unseen(items, prior, anchors, np.isin(np.arange(len(ids)),fit))
    labeled = records(DATA/"train_gold.json")
    by_id = {row["item_id"]:row for row in labeled}
    by_query = {row["query_id"]:row for row in labeled}
    held = [by_query[qid] for qid in qids]
    indexed = np.r_[fit, gold[~source]]
    refs = [by_id[ids[i]] for i in indexed]
    cache = OUT/"alternate_review_features.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if not np.array_equal(saved["items"], items) or not np.array_equal(saved["indexed"], indexed):
                raise ValueError("Alternate features are not aligned")
            other_pool, other_x, other_ends, initial, known = (
                saved[k] for k in ("pool","x","ends","anchor","known"))
    else:
        catalog = records(DATA/"catalog.json")
        ref_views = refs[:len(fit)] + [
            {"reviews": ["", *row["reviews"][1:4], ""]} for row in refs[len(fit):]]
        query_views = [{"reviews": [row["reviews"][0], "", "", "", row["reviews"][4]]} for row in held]
        other_pool, other_x, other_ends, initial, known = extract(
            catalog, fit, indexed, ref_views, query_views, items, base, anchors, True)
        np.savez_compressed(cache, items=items, indexed=indexed, pool=other_pool, x=other_x,
                            ends=other_ends, anchor=initial, known=known)
    original, rival_features = load_inputs("valid", items, qids)
    with np.load(MEMORY_OUT/"validation_features.npz") as saved:
        primary_anchor = saved["anchor"]
    primary = prepare(items, base, original, rival_features, pool, x, ends, primary_anchor, primary_known)
    other = prepare(items, base, original, rival_features, other_pool, other_x, other_ends, initial, known)
    cols = 13 if args.date_only else 21
    features = np.column_stack((x, extra[:, :cols]))
    other_meta = metadata_features(metadata(held)[:,[0,4]], metadata(refs)[:,1:4],
                                   indexed, other_pool, other_ends, len(ids))
    other_features = np.column_stack((other_x, other_meta[:, :cols]))
    truth = items == gold[:,None]
    r1 = np.repeat(np.arange(len(items)), np.diff(ends))
    r2 = np.repeat(np.arange(len(items)), np.diff(other_ends))
    oof, ref_score, meta_score = np.empty_like(base), np.empty(len(other_pool)), np.empty(len(other_pool))
    for train, held_fold in folds:
        learn, eval_rows = np.isin(r1, train), np.isin(r2, held_fold)
        joint = fit_model(primary[train].reshape(-1, primary.shape[-1]), truth[train].ravel())
        oof[held_fold] = predict_rows(joint, other[held_fold])
        ref_score[eval_rows] = fit_model(x[learn],target[learn]).booster_.predict(other_x[eval_rows])
        meta_score[eval_rows] = fit_model(features[learn],target[learn]).booster_.predict(other_features[eval_rows])
    for i, (start, stop) in enumerate(zip(other_ends[:-1], other_ends[1:], strict=True)):
        ref_score[start:stop][~np.isin(other_pool[start:stop], items[i])] = -np.inf
    v15 = swap(other_pool, other_ends, initial, known, ref_score, .025, compare_all=True)
    anchor = initial.copy()
    for train, held_fold in folds:
        rate = indexed_rate(fit_scores[train], warm_strength(items[held_fold], oof[held_fold], known), source[train])
        anchor[held_fold] = recover(items[held_fold], v15[held_fold], known, oof[held_fold],
                                    prior[held_fold], specialist[held_fold], rate)[0]
    cold = ~known[items]
    score = .5*oof + .5*calibrate(items, oof, .65*normalized(items,prior,cold)+.35*specialist, cold)
    result = select(items, anchor, align_scores(items, known, other_pool, other_ends, meta_score),
                    score, known, args.weight, args.margin, args.cap)
    before, after = [(row == gold[:,None]).any(1) for row in (anchor, result)]
    summary = {"queries": len(items), "v18_hits": int(before.sum()), "hits": int(after.sum()),
               "gained": int((after & ~before).sum()), "lost": int((before & ~after).sum()),
               "folds": [int(after[t].sum()-before[t].sum()) for _,t in folds]}
    (OUT/"alternate_metrics.json").write_text(json.dumps(summary,indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)


def predict(args, ids, x, target, extra):
    cols = 13 if args.date_only else extra.shape[1]
    model = fit_model(np.column_stack((x, extra[:, :cols])), target)
    with np.load(JOINT_OUT/"test_scores.npz") as src, np.load(COLD_OUT/"test_specialist_scores.npz") as cold:
        items, qids, odds = src["items"], src["qids"], src["scores"]
        if not np.array_equal(cold["items"], items) or not np.array_equal(cold["qids"], qids):
            raise ValueError("Test score caches disagree")
        known, prior, signal = cold["known"], cold["catalog_prior"], cold["learned"]
    query = records(DATA/"test_queries.json")
    if qids.tolist() != [row["query_id"] for row in query]:
        raise ValueError("Test queries are out of order")
    indexed = np.flatnonzero(known)
    by_item = {r["item_id"]:r for r in records(DATA/"train_gold.json")}
    anchor = read_anchors(V18_CSV, qids, ids)
    with np.load(JOINT_OUT/"test_review_evidence.npz") as source:
        if not np.array_equal(source["items"], items) or not np.array_equal(source["qids"], qids):
            raise ValueError("Test review evidence does not match test scores")
        pool, ends, memory = source["pool"], source["ends"], source["memory"]
    q = metadata(query)
    refs = metadata([by_item[ids[i]] for i in indexed])
    p = np.zeros(len(pool), dtype=np.float64)
    for offset in range(5):
        query_view = q[:, (offset+np.arange(2)) % 5]
        reference_view = refs[:, (offset+np.arange(3)) % 5]
        feature = metadata_features(query_view, reference_view, indexed, pool, ends, len(ids))
        p += model.booster_.predict(np.column_stack((memory, feature[:, :cols]))) / 5
    unindexed = ~known[items]
    score = .5*odds + .5*calibrate(items, odds, .65*normalized(items,prior,unindexed)+.35*signal, unindexed)
    out = select(items, anchor, align_scores(items, known, pool, ends, p), score, known,
                 args.weight, args.margin, args.cap)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[out])
    check(SUBMISSION, DATA)
    report = {"queries": len(out), "changed": int((out != anchor).any(1).sum())}
    (OUT/"prediction_changes.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--alternate-check", action="store_true")
    parser.add_argument("--date-only", action="store_true")
    parser.add_argument("--weight", type=float, default=1.)
    parser.add_argument("--margin", type=float, default=.005)
    parser.add_argument("--cap", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, ids, known, anchor, score, pool, x, ends, target, extra, folds = validation()
    if args.predict:
        predict(args, ids, x, target, extra)
    elif args.alternate_check:
        alternate_check(items, gold, ids, known, pool, x, ends, target, extra, folds, args)
    else:
        score_validation(items, gold, known, anchor, score, pool, x, ends, target, extra, folds)
