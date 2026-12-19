"""Append translation candidates and score only the additions on the frozen v33 benchmark."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from lexical_matching_eval import AUDIT as V38, PARTITIONS, benchmark
from lexical_translation import likelihood_projection
from retrieval_audit import ERRORS, changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v41_expanded_union")
V40 = Path("outputs/v40_reverse_lexical_likelihood")
DEPTHS = (10, 30, 50, 100, 300)


def additions(retained, translation):
    new = np.full(translation.shape, -1, np.int32)
    overlap = np.zeros(translation.shape, bool)
    for q, (original, challenger) in enumerate(zip(retained, translation, strict=True)):
        present = challenger >= 0
        overlap[q] = present & np.isin(challenger, original)
        distinct = challenger[present & ~overlap[q]]
        if len(np.unique(distinct)) != len(distinct):
            raise ValueError("Translation archive contains duplicate candidates")
        new[q, :len(distinct)] = distinct
    return new, overlap


def score_additions(new, qids, gold):
    with np.load(V38 / "inputs.npz") as saved:
        if not np.array_equal(saved["qids"], qids):
            raise ValueError("New candidate scoring uses another query split")
        n_fit, paired = int(saved["n_fit"]), saved["paired"]
    reviews = load_npz(V38 / "review.npz")[n_fit:]
    title = normalize(load_npz(V38 / "title.npz"), norm="l1")
    body = normalize(load_npz(V38 / "body.npz"), norm="l1")
    forward_scores = np.full(new.shape, np.nan, np.float32)
    reverse_scores = np.full(new.shape, np.nan, np.float32)
    started = time.perf_counter()
    for fold, (_, held) in enumerate(GroupKFold(4).split(gold, groups=gold)):
        prefix = V38 / f"fold{fold}"
        with np.load(prefix.with_suffix(".npz")) as saved:
            if not np.array_equal(saved["held"], held) or np.intersect1d(paired[saved["fit"]], gold[held]).size:
                raise ValueError("An added candidate was scored with another product fold")
            title_bg, review_bg = saved["p_title"], saved["p_review"]
        forward = load_npz(prefix.with_suffix(".forward.npz"))
        reverse = load_npz(prefix.with_suffix(".reverse.npz"))
        projected = likelihood_projection(reviews[held], forward, title_bg)
        for i, q in enumerate(held):
            present = new[q] >= 0
            item = new[q, present]
            observed = reviews[q].indices
            if not len(item) or not len(observed):
                continue
            forward_scores[q, present] = (projected[i] @ title[item].T).toarray().ravel()
            conditional = (body[item] @ reverse[:, observed]).toarray()
            reverse_scores[q, present] = np.log1p((.7/.3)*conditional/review_bg[observed]).mean(1)
        print("v41 scored added candidates in fold", fold+1, flush=True)
    return forward_scores, reverse_scores, time.perf_counter()-started


def exchange(anchor, retained, new, known, old, novel, protect, margin):
    result = anchor.copy()
    for q, (base, challenger) in enumerate(zip(retained, new, strict=True)):
        current = anchor[q]
        outside = np.flatnonzero((challenger >= 0) & ~np.isin(challenger, current) & np.isfinite(novel[q]).all(1))
        incumbent, slot = np.nonzero(base[:, None] == current[None, protect:])
        if not len(outside) or not len(incumbent):
            continue
        a, b = np.meshgrid(outside, np.arange(len(incumbent)))
        old_score = old[q, incumbent[b]]
        scale = np.maximum(np.quantile(old[q], .95, axis=0), 1e-6)
        gains = (novel[q, a] - old_score)/scale
        same = known[challenger[a]] == known[base[incumbent[b]]]
        allowed = same & (gains >= margin).all(2)
        if allowed.any():
            best = np.unravel_index(np.where(allowed, gains.mean(2), -np.inf).argmax(), allowed.shape)
            result[q, protect+slot[b[best]]] = challenger[a[best]]
    return result


def append_errors(comparisons):
    path = ERRORS.with_suffix(".tmp")
    keys = {key for key, *_ in comparisons}
    with ERRORS.open(newline="", encoding="utf-8") as source, path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerows(row for row in csv.reader(source) if row[0] not in keys)
        writer.writerows((key, split, qid, int(old <= 10), int(new <= 10), int(old > 10 and new <= 10),
                          int(old <= 10 and new > 10), "", "", "", "", int(new) if new <= 10 else "")
                         for key, split, qids, before, after in comparisons
                         for qid, old, new in zip(qids, before, after, strict=True))
    path.replace(ERRORS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    retained = data["retained"]
    with np.load(V38 / "full_catalog.npz") as saved:
        if not np.array_equal(saved["qids"], qids):
            raise ValueError("Translation ranking uses another validation split")
        translation = saved["ranking"]
    new, overlap = additions(retained, translation)
    cache = OUT / "extra_scores.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if not np.array_equal(qids, saved["qids"]) or not np.array_equal(new, saved["new"]):
                raise ValueError("Added candidates differ from the saved scores")
            forward, reverse, elapsed = saved["forward"], saved["reverse"], float(saved["seconds"])
    else:
        forward, reverse, elapsed = score_additions(new, qids, gold)
        np.savez_compressed(cache, qids=qids, new=new, forward=forward, reverse=reverse, seconds=elapsed)
    with np.load(V38 / "scores.npz") as first, np.load(V40 / "scores.npz") as second:
        for saved in (first, second):
            if not np.array_equal(saved["pool"], retained) or not np.array_equal(saved["qids"], qids):
                raise ValueError("Incumbent scores are aligned to another shortlist")
        old = np.stack((first["v38_ibm1_title"], second["v40_body_likelihood"]), axis=2)
    score = np.stack((forward, reverse), axis=2)
    retained_hit = ranks_of(retained, gold) <= retained.shape[1]
    extra_rank = ranks_of(new, gold)
    original_hit = ranks_of(data["original"], gold) <= data["original"].shape[1]
    stats = {}
    for k in DEPTHS:
        prefix = translation[:, :k]
        extra = int((extra_rank <= k).sum())
        pairs = int((new[:, :k] >= 0).sum())
        stats[k] = {"oracle": float((retained_hit | (extra_rank <= k)).mean()), "extra_targets": extra,
                    "extra_pairs": pairs, "new_pair_precision": extra/max(pairs, 1),
                    "translation_prefix_overlap": float(overlap[:, :k].sum()/max((prefix >= 0).sum(), 1)),
                    "mean_union_size": float(retained.shape[1]+pairs/len(gold))}
        print("v41 appended", k, stats[k], flush=True)
    q = np.flatnonzero(extra_rank <= 300)
    with (OUT / "added_target_audit.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow(("query_id", "target_catalog_index", "translation_rank", "novel_rank", "in_original_160",
                         "main_stage", "alternate_stage", "forward_score_available", "reverse_score_available"))
        trans_rank = ranks_of(translation, gold)
        writer.writerows((qids[i], int(gold[i]), int(trans_rank[i]), int(extra_rank[i]), int(original_hit[i]),
                          int(data["main_actual_stage_rank"][i] <= 300), int(data["alternate_actual_stage_rank"][i] <= 300),
                          int(np.isfinite(forward[i, extra_rank[i]-1])), int(np.isfinite(reverse[i, extra_rank[i]-1])))
                         for i in q)
    logs, per_query, artifacts = [], [], {"qids": qids}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for name in PARTITIONS:
        anchor, known = data[f"{name}_anchor"], data[f"{name}_known"]
        before = ranks_of(anchor, gold)
        for key, protected, margin in (("v41_add100_dual_margin", 5, .20), ("v41_add100_dual_guard", 8, .40)):
            started = time.perf_counter()
            after = exchange(anchor, retained, new[:, :100], known, old, score[:, :100], protected, margin)
            elapsed_policy = time.perf_counter()-started
            if not np.array_equal(anchor[:, :protected], after[:, :protected]) or not np.array_equal(known[anchor], known[after]):
                raise ValueError("Replacement changed the protected prefix or slot group")
            rank = ranks_of(after, gold)
            record = describe(key, rank, 10, before, name, "validation", "python -B expanded_candidate_union.py",
                              candidate_hit=(extra_rank <= 100) | retained_hit | (before <= 10))
            record.update(baseline_version="v33", swaps=int((anchor != after).any(1).sum()),
                          unique_outside_retained=int(((rank <= 10) & (before > 10) & ~retained_hit).sum()),
                          extra_scoring_seconds=elapsed, inference_seconds=elapsed_policy, train_seconds=0.,
                          oracle_r400=stats[100]["oracle"], folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
            logs.append(record)
            artifacts[f"{name}_{key}"] = after
            per_query.append((key, name, qids, before, rank))
            print(name, key, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **artifacts)
    (OUT / "metrics.json").write_text(json.dumps({"union": stats, "scoring_seconds": elapsed,
                                                  "rows": logs}, indent=2)+"\n", encoding="utf-8")
    append_errors(per_query)
    update_experiments(logs)


if __name__ == "__main__":
    main()
