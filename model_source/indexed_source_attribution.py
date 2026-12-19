"""Measure which archived experts account for the indexed slot gains."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from check_submission import check
from competitive_query_ensemble import archive_scores, join_rows, normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from indexed_phrase_residual import OUT as V32, ref_logits, subpool
from indexed_phrase_slot_ensemble import ANCHOR, PARENT, V22, V30, verify, verify_submission_hashes
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import records, submit
from retrieval_audit import V04, changes, describe, ranks_of, update_experiments
from robust_slot_ensemble import V56, choose
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v68_indexed_attribution")
COMMAND = "python -B indexed_source_attribution.py"
SUBMISSION = Path("submission/v68_indexed_reference_pool/2024320335_final.csv")


def warm_result(before, after, known):
    q, slot = np.nonzero(before != after)
    valid = known[after[q, slot]]
    result = before.copy()
    result[q[valid], slot[valid]] = after[q[valid], slot[valid]]
    return result


def warm_probabilities(pool, metadata, known, phrases, scores, view):
    items, ends, a, b = (phrases[f"{view}_{k}"] for k in ("pool", "ends", "base", "paired"))
    phrase = np.zeros(pool.shape)
    legacy = np.full(pool.shape, -np.inf)
    logits = (ref_logits(a)+ref_logits(b))/2
    for q, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
        lookup = {item: i for i, item in enumerate(pool[q])}
        positions = np.array([lookup[item] for item in items[lo:hi]], dtype=np.int32)
        phrase[q, positions] = scores[lo:hi]
        legacy[q, positions] = logits[lo:hi]
    mass = (metadata*known[pool.clip(min=0)]).sum(1, keepdims=True)
    return normalize(phrase)*mass, ranked_probability(legacy, .95)*mass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, predictions = [], [], {"qids": qids}
    with np.load(V56) as saved, np.load(V32 / "features.npz") as phrases, np.load(V32 / "oof_scores.npz") as indexed:
        if not all(np.array_equal(z["qids"], qids) for z in (saved, phrases, indexed)):
            raise ValueError("The experts use another validation split")
        for name in PARTITIONS:
            start = time.perf_counter()
            anchor = saved[f"{name}_v56_strong_view"]
            parent, known = data[f"{name}_anchor"], data[f"{name}_known"]
            pool, _, evidence = archive_scores(gold, qids, data | {f"{name}_anchor": anchor}, name)
            metadata, _, specialized, _, incumbent = np.moveaxis(evidence, -1, 0)
            phrase, reference = warm_probabilities(pool, metadata, known, phrases, indexed[name], name)
            no_joint = evidence.copy()
            no_joint[..., 1] = metadata
            no_lexical = evidence.copy()
            no_lexical[..., 3] = 0.
            broader_reference = np.stack((metadata, metadata, phrase, reference/.8, incumbent), axis=2)
            learned_reference = np.stack((metadata, metadata, specialized, reference/.8, incumbent), axis=2)
            before = ranks_of(anchor, gold)
            for method, scores in (("omit_v29", no_joint), ("omit_v42", no_lexical),
                                   ("legacy_ref_substitute", learned_reference),
                                   ("reference_only_pool", broader_reference)):
                trial = choose(anchor, parent, known, pool, scores, .006)
                result = warm_result(anchor, trial, known)
                rank = ranks_of(result, gold)
                coverage = (before <= 10) | ((pool == gold[:, None]) & (scores[..., 2] > 0)
                                             & known[pool.clip(min=0)]).any(1)
                key = "v68_"+method
                row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=coverage)
                row.update(baseline_version="v56", candidate_union_oracle=float(coverage.mean()),
                           swaps=int((result != anchor).any(1).sum()), inference_seconds=time.perf_counter()-start,
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                comparisons.append((key, name, qids, before, rank))
                predictions[f"{name}_{key}"] = result
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "swaps", row["swaps"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


def export():
    from indexed_joint_recovery import phrase_test

    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    policy = "v68_reference_only_pool"
    eligible = [r for r in metrics if r["experiment"] == policy]
    if len(eligible) != 2 or not all(r["delta_hits"] > 0 for r in eligible):
        raise ValueError("The reference-only policy needs gains in both validation views")
    verify_submission_hashes(ANCHOR, PARENT)
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(V22 / "test_joint_scores.npz") as old, np.load("outputs/v24_vote_age/test_scores.npz") as vote, \
         np.load("outputs/v23_review_pair_history/test_scores.npz") as pair:
        qids, original, known, meta = (old[k] for k in ("qids", "items", "known", "scores"))
        if (not all(np.array_equal(a[k], v) for a in (vote, pair) for k, v in
                    (("qids", qids), ("items", original), ("known", known)))
                or not all(np.array_equal(vote[k], pair[k]) for k in ("pool", "ends"))):
            raise ValueError("The reference and metadata test candidates are misaligned")
        ref, ends, b, p = vote["pool"], vote["ends"], vote["scores"], pair["paired"]
    anchor, parent, earlier = (read_anchors(path, qids, ids) for path in (ANCHOR, PARENT, V30))
    member = original[..., None] == anchor[:, None, 5:]
    meta = normalize(meta)
    replaceable = known[original] & member.any(2) & (meta > 0) & (meta <= .055)
    rows = np.flatnonzero((anchor == parent).all(1) & replaceable.any(1))
    sizes = np.diff(ends)[rows]
    local = np.r_[0, sizes.cumsum()]
    take = np.repeat(ends[rows], sizes)+np.arange(local[-1])-np.repeat(local[:-1], sizes)
    take_phrase, local = subpool(ref[take], local, b[take], p[take], earlier[rows])
    take = take[take_phrase]
    ref, b, p = ref[take], b[take], p[take]
    train, test = (records(DATA / name) for name in ("train_gold.json", "test_queries.json"))
    if not np.array_equal(qids, [r["query_id"] for r in test]):
        raise ValueError("Official test query order changed")
    logits = phrase_test(qids, ids, train, test, rows, ref, local, output=OUT)
    pool = join_rows(original[rows], anchor[rows], ref, local)
    a = scatter(pool, original[rows], meta[rows])
    flat = {f"test_{k}": v for k, v in (("pool", ref), ("ends", local), ("base", b), ("paired", p))}
    phrase, legacy = warm_probabilities(pool, a, known, flat, logits, "test")
    expert = np.stack((a, a, phrase, legacy/.8, np.zeros_like(a)), axis=2)
    result = anchor.copy()
    result[rows] = warm_result(anchor[rows], choose(anchor[rows], parent[rows], known, pool, expert, .006), known)
    verify(result, anchor, known)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest, policy=policy,
                  changed_vs_v56=int((result != anchor).any(1).sum()), kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-reference-only", action="store_true")
    args = parser.parse_args()
    export() if args.export_reference_only else main()
