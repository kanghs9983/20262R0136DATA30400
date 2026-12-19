"""Audit v68-style joint recovery with the same frozen catalog nomination in validation and test."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from boundary_posterior import adjust
from boundary_recovery_portfolio import OUT as V75, combine
from check_submission import check
from competitive_query_ensemble import join_rows, normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from indexed_joint_recovery import joint_test, phrase_test
from indexed_phrase_residual import OUT as V32, subpool
from indexed_phrase_slot_ensemble import PARENT, V30, verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION, warm_result
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import records, submit
from portable_recovery_cascade import OUT as V79, official_inputs, production_posterior, verify_text
from retrieval_audit import changes, describe, ranks_of, update_experiments
from robust_slot_ensemble import choose
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v82_independent_reference_cascade")
COMMAND = "cache/context-env/Scripts/python.exe -B independent_reference_cascade.py"
V29 = Path("outputs/v29_slot_rebalance")
V22 = Path("outputs/v22_metadata_allocation")
TEXT = Path("outputs/v59_counterfactual_swap")
SUBMISSION = Path("submission/v82_independent_reference_cascade/2024320335_final.csv")


def reference_distribution(pool, ends, values, items):
    result = np.zeros(items.shape)
    for q, (row, lo, hi) in enumerate(zip(items, ends[:-1], ends[1:], strict=True)):
        lookup = dict(zip(pool[lo:hi], values[lo:hi], strict=True))
        result[q] = [lookup.get(item, 0.) for item in row]
    return normalize(result)


def predict(anchor, eligible, known, original, v22, v29, cross, refs, ends, phrases):
    items = join_rows(original, anchor, refs, ends)
    early = scatter(items, original, normalize(v22))
    joint = scatter(items, original, normalize(v29))
    mass = (early*known[items.clip(min=0)]).sum(1, keepdims=True)
    ref = reference_distribution(refs, ends, phrases, items)
    catalog = ranked_probability(scatter(items, original, cross, -np.inf), .85)
    specialized = normalize(ref*mass+catalog*(1-mass))
    missing = np.zeros(items.shape)
    scores = np.stack((early, joint, specialized, missing, missing), axis=2)
    replacement = choose(anchor, eligible, known, items, scores, .006)
    result = warm_result(anchor, replacement, known)
    return result, items


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    original = data["original"]
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, details, predictions = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as v68, np.load(V79 / "predictions.npz") as portable, \
         np.load(V75 / "predictions.npz") as v75, np.load(V22 / "oof_scores.npz") as legacy, \
         np.load(V29 / "oof_scores.npz") as joint, np.load(V32 / "features.npz") as refs, \
         np.load(V32 / "oof_scores.npz") as phrase, np.load(TEXT / "valid_cross.npz") as text, \
         np.load("outputs/v30_evidence_cross_encoder/valid_scores.npz") as cold:
        if (not all(np.array_equal(f["qids"], qids) for f in (v68, portable, v75, refs, phrase, text))
                or not all(np.array_equal(f["items"], original) for f in (legacy, joint, text, cold))
                or not all(np.array_equal(f["gold"], gold) for f in (legacy, joint, cold))):
            raise ValueError("Production-style reference branches use another split")
        cross = np.where(text["mask"], text["scores"], np.where(cold["selected"], cold["scores"], -np.inf))
        for name in PARTITIONS:
            start = time.perf_counter()
            anchor = v68[f"{name}_v68_reference_only_pool"]
            parent, known = data[f"{name}_anchor"], data[f"{name}_known"]
            ref, ends = (refs[f"{name}_{key}"] for key in ("pool", "ends"))
            recovered, candidates = predict(anchor, parent, known, original, legacy[f"{name}_joint"],
                                            joint[name], cross, ref, ends, phrase[name])
            alternative = portable[f"{name}_v79_cascade"]
            before, prior = ranks_of(anchor, gold), ranks_of(alternative, gold)
            best = ranks_of(v75[f"{name}_v75_active"], gold)
            cover = (before <= 10) | (candidates == gold[:, None]).any(1) | (prior <= 10)
            for label, result in (("reference", recovered), ("combined", combine(anchor, (alternative, recovered)))):
                rank = ranks_of(result, gold)
                key = "v82_"+label
                row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=cover)
                row.update(baseline_version="v68", candidate_union_oracle=float(cover.mean()),
                           swaps=int((anchor != result).sum()), inference_seconds=time.perf_counter()-start,
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                           delta_hits_vs_v79=changes(rank, prior)["delta_hits"],
                           delta_hits_vs_v75=changes(rank, best)["delta_hits"])
                logs.append(row)
                details.append((key, name, qids, before, rank))
                predictions[f"{name}_{key}"] = result
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "v79 gain", row["delta_hits_vs_v79"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    append_errors(details)
    update_experiments(logs)


def test_reference():
    ids, qids, original, known, _, _, anchor, _ = official_inputs(require_all=False)
    path = OUT / "test_reference.npz"
    verify_submission_hashes(CHAMPION, PARENT)
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["qids"], qids) or not np.array_equal(saved["anchor"], anchor):
                raise ValueError("The saved reference policy uses a different champion or split")
            return saved["predictions"]
    with np.load(V22 / "test_joint_scores.npz") as prior, np.load("outputs/v24_vote_age/test_scores.npz") as vote, \
         np.load("outputs/v23_review_pair_history/test_scores.npz") as pair, np.load(TEXT / "test_cross.npz") as text, \
         np.load("outputs/v30_evidence_cross_encoder/test_scores.npz") as old:
        if (not all(np.array_equal(f["qids"], qids) and np.array_equal(f["items"], original)
                    for f in (prior, vote, pair, text, old))
                or not all(np.array_equal(vote[k], pair[k]) for k in ("known", "pool", "ends"))
                or not np.array_equal(known, vote["known"]) or not np.array_equal(known, prior["known"])):
            raise ValueError("The test reference inputs do not share the same candidate generation")
        meta = prior["scores"]
        refs, ends, base = (vote[k] for k in ("pool", "ends", "scores"))
        paired = pair["paired"]
        cross = np.where(text["mask"], text["scores"], np.where(old["selected"], old["scores"], -np.inf))
    parent, earliest = (read_anchors(p, qids, ids) for p in (PARENT, V30))
    current = original[..., None] == anchor[:, None, :]
    lower_risk = .78*normalize(meta)
    potential = (known[original] & current[..., 5:].any(2) & (lower_risk <= .055)).any(1)
    rows = np.flatnonzero((anchor == parent).all(1) & potential)
    train, test = (records(DATA / k) for k in ("train_gold.json", "test_queries.json"))
    if not np.array_equal(qids, [r["query_id"] for r in test]):
        raise ValueError("The test reference policy uses another query order")
    joint = joint_test(original, qids, known, ids, train, test, rows, output=OUT)
    width = np.diff(ends)[rows]
    limits = np.r_[0, width.cumsum()]
    cut = np.repeat(ends[rows], width)+np.arange(limits[-1])-np.repeat(limits[:-1], width)
    selected, limits = subpool(refs[cut], limits, base[cut], paired[cut], earliest[rows])
    phrase_refs = refs[cut[selected]]
    phrase = phrase_test(qids, ids, train, test, rows, phrase_refs, limits, output=OUT)
    result = anchor.copy()
    result[rows], _ = predict(anchor[rows], parent[rows], known, original[rows], meta[rows], joint,
                              cross[rows], phrase_refs, limits, phrase)
    if not np.array_equal(anchor[:, :5], result[:, :5]) or not np.array_equal(known[result], known[anchor]):
        raise ValueError("The independent reference pass changed protected items")
    np.savez_compressed(path, qids=qids, anchor=anchor, predictions=result)
    print("Official reference swaps", int((result != anchor).sum()), flush=True)
    return result


def export():
    rows = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    chosen = [r for r in rows if r["experiment"] == "v82_combined"]
    if len(chosen) != 2 or not all(r["delta_hits"] > 0 and r["delta_hits_vs_v79"] > 0 for r in chosen):
        raise ValueError("The reference branch must improve both matched validation views")
    started = time.perf_counter()
    reference = test_reference()
    ids, qids, anchor, pool, p = production_posterior()
    base = combine(anchor, (adjust(anchor, pool, p, "three_active"), verify_text(ids, qids, anchor, pool, p)))
    result = combine(anchor, (base, reference))
    if not np.array_equal(result[:, :3], anchor[:, :3]) or (result != anchor).sum(1).max() > 3:
        raise ValueError("The combined test recommendation changed protected positions")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), sha256=digest, rows=len(qids),
                  changed_queries=int((result != anchor).any(1).sum()), changed_slots=int((result != anchor).sum()),
                  seconds=time.perf_counter()-started, kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_mutually_exclusive_group()
    sub.add_argument("--prepare-test", action="store_true")
    sub.add_argument("--export", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare_test:
        test_reference()
    elif args.export:
        export()
    else:
        main()
