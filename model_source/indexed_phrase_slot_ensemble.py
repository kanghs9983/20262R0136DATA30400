"""Apply indexed slot-risk control using the wider, cached phrase candidate pool."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from check_submission import check
from competitive_query_ensemble import normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from indexed_phrase_residual import OUT as V32, ref_logits, subpool
from indexed_phrase_submission import V30, required_pairs
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import submit
from retrieval_audit import V04, baseline, changes, describe, ranks_of, update_experiments
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v67_indexed_phrase_slots")
V22 = Path("outputs/v22_metadata_allocation")
V56 = Path("outputs/v56_portable_review_consensus")
ANCHOR = Path("submission/v56_portable_review_consensus/2024320335_final.csv")
PARENT = Path("submission/v33_indexed_attributes/2024320335_final.csv")
SUBMISSION = Path("submission/v67_indexed_phrase_slots/2024320335_final.csv")
COMMAND = "python -B indexed_phrase_slot_ensemble.py"
POLICIES = ("metadata_phrase", "three_source")


def verify_submission_hashes(*paths):
    config = json.loads(Path("outputs/best_config.json").read_text(encoding="utf-8"))
    history = {}
    while config:
        history[Path(config["submission"])] = config["sha256"]["submission"]
        config = config.get("previous_best")
    for path in paths:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != history[path]:
                raise ValueError(f"The preserved submission checksum changed: {path}")


def distributions(original, known, metadata, pool, ends, base, paired, phrase, needed):
    shape = (len(original), int(np.diff(ends).max()))
    items = np.full(shape, -1, np.int32)
    ref = np.full(shape, -np.inf)
    local = np.zeros(shape)
    scored = np.zeros(shape, dtype=bool)
    row = np.repeat(np.arange(len(original)), np.diff(ends))
    col = np.arange(len(pool))-ends[row]
    items[row, col] = pool
    ref[row, col] = (ref_logits(base)+ref_logits(paired))/2
    local[row, col] = phrase
    scored[row, col] = needed
    if not known[pool].all():
        raise ValueError("A phrase candidate has no reference reviews")
    metadata = normalize(metadata)
    warm_mass = (metadata*known[original]).sum(1, keepdims=True)
    reference = ranked_probability(ref, .95)*warm_mass
    phrase_mass = (reference*scored).sum(1, keepdims=True)
    # Keep the original probability mass of pairs without phrase predictions.
    phrase = np.where(scored, normalize(np.where(scored, local, 0.))*phrase_mass, reference)
    return items, scored, scatter(items, original, metadata), reference, phrase


def choose(anchor, parent, dist, method):
    items, scored, meta, ref, phrase = dist
    result = anchor.copy()
    for q in np.flatnonzero((anchor == parent).all(1)):
        current = items[q, :, None] == anchor[q]
        incoming = np.flatnonzero(scored[q] & ~current.any(1))
        outgoing = np.flatnonzero(scored[q] & current[:, 5:].any(1) & (meta[q] > 0))
        if not len(incoming) or not len(outgoing):
            continue
        x, y = np.meshgrid(incoming, outgoing)
        if method == "metadata_phrase":
            lower = np.minimum(meta[q, x], phrase[q, x])
            risk = np.maximum(meta[q, y], phrase[q, y])
            permits = ref[q, x]-ref[q, y] >= -.006
        else:
            experts = np.stack((meta[q], ref[q], phrase[q]), axis=1)
            lower = np.median(experts[x], axis=2)
            risk = experts[y].max(2)
            permits = (experts[x] > experts[y]).sum(2) >= 2
        gain = lower-risk
        permits &= (lower >= .012) & (risk <= .055) & (gain >= .006)
        if permits.any():
            best = np.unravel_index(np.where(permits, gain, -np.inf).argmax(), gain.shape)
            result[q, current[y[best]].argmax()] = items[q, x[best]]
    return result


def verify(result, anchor, known):
    if (not np.array_equal(result[:, :5], anchor[:, :5])
            or not np.array_equal(known[result], known[anchor]) or (result != anchor).sum(1).max() > 1):
        raise ValueError("Indexed slot control modified a protected entry")


def evaluate():
    start = time.perf_counter()
    gold, qids, benchmark_data = benchmark()
    original = benchmark_data["original"]
    _, _, _, cases = baseline()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, pairs, predictions = [], [], {"qids": qids}
    with np.load(V56 / "predictions.npz") as champion, np.load(V22 / "oof_scores.npz") as meta, \
         np.load(V32 / "features.npz") as features, np.load(V32 / "oof_scores.npz") as scores:
        if (not all(np.array_equal(cache["qids"], qids) for cache in (champion, features, scores))
                or not np.array_equal(meta["items"], original) or not np.array_equal(meta["gold"], gold)):
            raise ValueError("The indexed phrase archives disagree on validation inputs")
        for name in PARTITIONS:
            anchor = champion[f"{name}_v56_strong_view"]
            parent, known = (benchmark_data[f"{name}_{k}"] for k in ("anchor", "known"))
            pool, ends, base, paired = (features[f"{name}_{k}"] for k in ("pool", "ends", "base", "paired"))
            needed = required_pairs(cases[name][1], pool, ends, base, paired)
            dist = distributions(original, known, meta[f"{name}_joint"], pool, ends, base, paired, scores[name], needed)
            before = ranks_of(anchor, gold)
            cover = (before <= 10) | ((dist[0] == gold[:, None]) & dist[1]).any(1)
            for method in POLICIES:
                result = choose(anchor, parent, dist, method)
                verify(result, anchor, known)
                key = "v67_"+method
                rank = ranks_of(result, gold)
                row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=cover)
                row.update(baseline_version="v56", candidate_union_oracle=float(cover.mean()),
                           swaps=int((result != anchor).any(1).sum()), inference_seconds=time.perf_counter()-start,
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                pairs.append((key, name, qids, before, rank))
                predictions[f"{name}_{key}"] = result
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "swaps", row["swaps"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    append_errors(pairs)
    update_experiments(logs)


def export(method):
    logs = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    rows = [r for r in logs if r["experiment"] == "v67_"+method]
    if len(rows) != 2 or not all(r["delta_hits"] > 0 for r in rows):
        raise ValueError("Export requires a positive paired gain in both local views")
    verify_submission_hashes(ANCHOR, PARENT)
    with np.load(V04 / "valid_features.npz") as source:
        ids = source["item_ids"]
    with np.load(V22 / "test_joint_scores.npz") as meta, np.load(V32 / "test_scores.npz") as phrases, \
         np.load("outputs/v24_vote_age/test_scores.npz") as vote, \
         np.load("outputs/v23_review_pair_history/test_scores.npz") as pair:
        qids, original, known, metadata = (meta[k] for k in ("qids", "items", "known", "scores"))
        for archive in (vote, pair):
            if (not np.array_equal(archive["qids"], qids) or not np.array_equal(archive["items"], original)
                    or not np.array_equal(archive["known"], known)):
                raise ValueError("The indexed test archives disagree on retrieval inputs")
        if not all(np.array_equal(vote[k], pair[k]) for k in ("pool", "ends")):
            raise ValueError("The reference archives disagree on pool membership")
        early = read_anchors(V30, qids, ids)
        pool, ends, base, paired = vote["pool"], vote["ends"], vote["scores"], pair["paired"]
        selected, ends = subpool(pool, ends, base, paired, early)
        pool, base, paired = pool[selected], base[selected], paired[selected]
        needed = required_pairs(early, pool, ends, base, paired)
        if any(not np.array_equal(phrases[k], v) for k, v in
               (("qids", qids), ("pool", pool), ("ends", ends), ("needed", needed))):
            raise ValueError("The phrase predictions do not align with test retrieval")
        dist = distributions(original, known, metadata, pool, ends, base, paired, phrases["probabilities"], needed)
    anchor, parent = (read_anchors(path, qids, ids) for path in (ANCHOR, PARENT))
    result = choose(anchor, parent, dist, method)
    verify(result, anchor, known)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    info = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest, policy=method,
                changes_vs_v56=int((result != anchor).any(1).sum()), kaggle_r10=None)
    (OUT / "submission_check.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    export(args.export) if args.export else evaluate()
