"""Compare v119/v121 cross-encoder evidence at the v103 boundary."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from check_submission import check, recorded_submission
from expanded_candidate_union import append_errors
from loss_controlled_consensus import FULL, PILOT, V102, V103
from prepare_long_cross import save_npz
from retrieval_audit import describe, ranks_of, update_experiments


OUT = Path("outputs/v170_v103_cross_agreement")
BENCHMARK = Path("outputs/v38_lexical_translation/benchmark.npz")
OFFICIAL = Path("outputs/v132_adaptive_qwen/official")
OFFICIAL_SHA = {
    "v119": "95c65bedf35fe28773c9179880855dd98e2c0791ffe02310b438b9460b02c6d0",
    "v121": "cb04b9e0dc56c6f735ff5bbf245d96a5059948f7d605c62bfc1856cd94268ef1",
}
VIEWS = ("main", "alternate")
METHODS = ("strict", "balanced")
EXPERIMENT = "v170_cross_agreement_"


def candidate_ranks(candidates, scores):
    ranks = np.argsort(-np.where(candidates >= 0, scores, -np.inf), axis=1, kind="stable")
    return np.take_along_axis(candidates, ranks, axis=1)


def select(anchor, known, candidates, probabilities, rule, adjustment=None):
    """Compare the same incoming and outgoing pair in both archives."""
    lists = [candidate_ranks(items, score) for items, score in zip(candidates, probabilities, strict=True)]
    final = anchor.copy()
    eligible = [set() for _ in final]
    depth = 10 if rule == "strict" else 20
    for i, previous in enumerate(anchor):
        lookup = [
            {int(product): float(prob) for product, prob in zip(items[i], score[i], strict=True)
             if product >= 0 and np.isfinite(prob) and prob > 0}
            for items, score in zip(candidates, probabilities, strict=True)
        ]
        old = set(previous)
        candidates_in_both = (set(lists[0][i, :depth]) & set(lists[1][i, :depth])) - old
        best = None
        for add in sorted(candidates_in_both & lookup[0].keys() & lookup[1].keys()):
            for slot in range(5, 10):
                evict = previous[slot]
                if known[add] != known[evict] or any(evict not in score for score in lookup):
                    continue
                eligible[i].add(add)
                margin = np.array([np.log(score[add] / score[evict]) for score in lookup])
                if rule == "strict":
                    merit = margin.min() - np.log(1.5)
                else:
                    merit = min(margin.mean() - np.log(1.5), margin.min() + np.log(1.1))
                if adjustment is not None:
                    merit += adjustment(i, evict) - adjustment(i, add)
                if merit > 0 and (best is None or merit > best[0]):
                    best = merit, slot, add
        if best is not None:
            final[i, best[1]] = best[2]
    if (np.diff(np.sort(final, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate catalog ID in final slate")
    if not np.array_equal(final[:, :5], anchor[:, :5]) or not np.array_equal(
            known[final[:, 5:]].sum(1), known[anchor[:, 5:]].sum(1)):
        raise ValueError("The v103 protected slots changed")
    return final, eligible, lists


def measure():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    metrics, errors, output = [], [], {}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with (np.load(V102 / "mapping.npz") as mapping, np.load(V103) as frozen,
          np.load(PILOT) as pilot, np.load(FULL) as full, np.load(BENCHMARK) as truth):
        qids, gold = mapping["qids"], mapping["gold"]
        if not np.array_equal(gold, truth["gold"]) or not all(
                np.array_equal(qids, z["qids"]) for z in (frozen, pilot, full, truth)):
            raise ValueError("Pre-Qwen results use a different validation split")
        for v in VIEWS:
            base = frozen[f"{v}_v103_cross_swap_v95_relative_gain"]
            known = truth[f"{v}_known"].astype(bool)
            pools = [z[f"{v}_pool"] for z in (pilot, full)]
            probs = [z[f"{v}_probability"] for z in (pilot, full)]
            old_rank = ranks_of(base, gold)
            old_hit = old_rank <= 10
            for rule in METHODS:
                result, eligible, ranked = select(base, known, pools, probs, rule)
                rank = ranks_of(result, gold)
                eligible_hit = np.fromiter((p in row for p, row in zip(gold, eligible, strict=True)), dtype=bool)
                candidate_hit = old_hit | np.logical_or.reduce([(p == gold[:, None]).any(1) for p in ranked])
                key = EXPERIMENT + rule
                row = describe(key, rank, 10, old_rank, v, "fixed_pre_qwen_oof", "cross_encoder_agreement.py",
                               time.perf_counter() - start, candidate_hit=candidate_hit)
                for n in (10, 20, 50, 100, 200, 300):
                    hit = old_hit | np.logical_or.reduce([(p[:, :n] == gold[:, None]).any(1) for p in ranked])
                    row[f"oracle_r{n}"] = float(hit.mean())
                row.update(baseline_version="v103", baseline_r10=float(old_hit.mean()), git_commit=commit,
                           oracle=float(candidate_hit.mean()), validation_queries=len(qids),
                           eligible_recoveries=int((eligible_hit & ~old_hit).sum()),
                           eligible_oracle=float((eligible_hit | old_hit).mean()),
                           changed_queries=int((result != base).any(1).sum()), qwen_allowed=False)
                metrics.append(row)
                errors.append((key, v, qids, old_rank, rank))
                output[f"{v}_{rule}"] = result
                print(key, v, row["r10"], row["new_hits"], row["lost_hits"], row["eligible_recoveries"], flush=True)
    save_npz(OUT / "predictions.npz", qids=qids, **output)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    update_experiments(metrics)
    append_errors(errors)


def export(rule):
    """Export the fixed policy using only the official non-Qwen v119/v121 stages."""
    from main import records, submit
    from v04_rival_fusion import read_anchors

    stats = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    retained = [r for r in stats if r["experiment"] == EXPERIMENT + rule]
    if len(retained) != 2 or min(r["delta_hits"] for r in retained) < 10:
        raise ValueError("The policy must gain at least ten net hits on both views")
    config = recorded_submission("v103_cross_swap")
    source = Path(config["submission"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["sha256"]["submission"]:
        raise ValueError("The v103 submission checksum differs")
    data = Path("data")
    catalog = records(data / "catalog.json")
    ids = np.array([r["item_id"] for r in catalog])
    qids = np.array([r["query_id"] for r in records(data / "test_queries.json")])
    known = np.isin(ids, [r["item_id"] for r in records(data / "train_gold.json")])
    original = read_anchors(source, qids, ids)
    paths = []
    for tag, expected in OFFICIAL_SHA.items():
        path = OFFICIAL / f"{tag}.npz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected official {tag} score archive")
        paths.append(path)
    with np.load(paths[0]) as pilot, np.load(paths[1]) as full:
        if not all(np.array_equal(qids, z["qids"]) for z in (pilot, full)):
            raise ValueError("Official cross-encoder evidence uses a different test order")
        if any(((z["pool"] < -1) | (z["pool"] >= len(ids))).any() for z in (pilot, full)):
            raise ValueError("Official evidence uses a different catalog index")
        final, _, _ = select(original, known, [z["pool"] for z in (pilot, full)],
                             [z["probability"] for z in (pilot, full)], rule)
    target = Path(f"submission/v170_v103_cross_agreement_{rule}/2024320335_final.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    submit(source, target, qids, ids[final])
    check(target, data)
    save_npz(OUT / f"official_{rule}.npz", qids=qids, final=final)
    (OUT / f"official_{rule}.json").write_text(json.dumps(dict(
        submission=target.as_posix(), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        changed_queries=int((original != final).any(1).sum()), qwen_allowed=False), indent=2)+"\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", choices=METHODS)
    args = parser.parse_args()
    export(args.export) if args.export else measure()
