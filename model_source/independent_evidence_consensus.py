"""Combine separately trained title prediction and single-review candidate votes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from boundary_posterior import OUT as V72
from check_submission import check
from competitive_query_ensemble import scatter
from expanded_candidate_union import append_errors
from independent_reference_cascade import OUT as V82, SUBMISSION as BASE
from independent_review_votes import OUT as V86, gpu_assets, invariants, review_support, score as vote_score, shortlist
from indexed_phrase_slot_ensemble import verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from lexical_translation import inputs
from main import records, submit
from portable_recovery_cascade import production_posterior
from retrieval_audit import changes, describe, ranks_of, update_experiments
from review_omission_veto import verify
from supervised_title_reconstruction import OUT as V88, get_model, official_review_features, score as title_score
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v89_independent_evidence_consensus")
SUBMISSION = Path("submission/v89_independent_evidence_consensus/2024320335_final.csv")
COMMAND = "cache/context-env/Scripts/python.exe -B independent_evidence_consensus.py"
POLICIES = ("agreement", "title_led")


def pairs(base, parent, items, prior, descriptor, mode):
    member = items[..., None] == base[:, None, :]
    keep = (member[..., 5:] & (base[:, 5:] == parent[:, 5:])[:, None]).any(2)
    unseen = (items >= 0) & ~member.any(2)
    good = unseen[:, :, None] & keep[:, None, :]
    evidence = np.where(np.isfinite(descriptor), descriptor, 0.)
    distance = evidence[:, :, None]-evidence[:, None, :]
    old = prior[:, :, None]-prior[:, None, :]
    if mode == "agreement":
        good &= (distance >= .16) & (old >= .003)
    else:
        good &= (distance >= .70) & (old >= -.003) & (descriptor[:, :, None] >= .55)
    return member, good


def select(base, items, member, applies, score, title, prior):
    review, weight = review_support(score)
    result = base.copy()
    for q in np.flatnonzero(applies.any((1, 2))):
        a, b = np.nonzero(applies[q])
        support = score[q, a]-score[q, b]
        normalized = ((review[q, a]-review[q, b])*weight[q]).sum(1)
        eligible = ((support >= .10).sum(1) >= 3) & (normalized >= .014) & (support.min(1) >= -1.25)
        if eligible.any():
            reward = normalized+(.035*(title[q, a]-title[q, b])) + .75*(prior[q, a]-prior[q, b])
            best = np.where(eligible, reward, -np.inf).argmax()
            result[q, member[q, b[best]].argmax()] = items[q, a[best]]
    return result


def audit_catalog(gold, qids, data, rank):
    outside = ranks_of(data["retained"], gold) > 300
    own = ranks_of(rank, gold)
    legacy = np.zeros(len(gold), dtype=bool)
    with np.load("outputs/v38_lexical_translation/full_catalog.npz") as z:
        if not np.array_equal(z["qids"], qids):
            raise ValueError("The old translation search uses a different evaluation split")
        legacy |= ranks_of(z["ranking"], gold) <= 300
    result = {str(k): {"new_outside_retained": int((outside & (own <= k)).sum()),
                       "new_outside_retained_and_v38": int((outside & ~legacy & (own <= k)).sum())}
              for k in (10, 20, 50, 100, 200, 300)}
    (OUT / "retrieval_complementarity.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("Title recovery outside prior sources", result["300"], flush=True)


def evaluate():
    gold, qids, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, predictions = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as champ, np.load(V82 / "predictions.npz") as start, \
         np.load(V86 / "predictions.npz") as votes, np.load(V88 / "predictions.npz") as title, \
         np.load(V72 / "predictions.npz") as shortlist_data:
        if not all(np.array_equal(z["qids"], qids) for z in (champ, start, votes, title, shortlist_data)):
            raise ValueError("Independent evidence archives use different held queries")
        audit_catalog(gold, qids, data, title["catalog_ranking"])
        for view in PARTITIONS:
            base, parent = start[f"{view}_v82_combined"], champ[f"{view}_v68_reference_only_pool"]
            items, prior = votes[f"{view}_items"], votes[f"{view}_prior"]
            descriptor = scatter(items, shortlist_data[f"{view}_pool"], title[f"{view}_signal"])
            with np.load(V86 / f"{view}_votes.npz") as available:
                if not np.array_equal(available["qids"], qids) or not np.array_equal(available["items"], items):
                    raise ValueError("The five review scores use different products")
                score = available["scores"]
            before, older = ranks_of(base, gold), ranks_of(parent, gold)
            for mode in POLICIES:
                member, applicable = pairs(base, parent, items, prior, descriptor, mode)
                result = select(base, items, member, applicable, score, descriptor, prior)
                invariants(base, parent, result)
                rank = ranks_of(result, gold)
                covered = (before <= 10) | ((items == gold[:, None]) & applicable.any(2)).any(1)
                key = "v89_"+mode
                row = describe(key, rank, 10, before, view, "validation", COMMAND, candidate_hit=covered)
                row.update(baseline_version="v82", candidate_union_oracle=float(covered.mean()),
                           swaps=int((base != result).sum()), delta_hits_vs_v68=changes(rank, older)["delta_hits"],
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                comparisons.append((key, view, qids, before, rank))
                predictions[f"{view}_{key}"] = result
                print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"], "swaps", row["swaps"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    append_errors(comparisons)
    update_experiments(logs)


def export(mode):
    rows = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    chosen = [r for r in rows if r["experiment"] == "v89_"+mode]
    if len(chosen) != 2 or not all(r["delta_hits"] > 0 for r in chosen):
        raise ValueError("The independent evidence consensus must improve both held views")
    verify_submission_hashes(CHAMPION)
    verify(BASE, V82)
    ids, qids, parent, pool, probabilities = production_posterior()
    base = read_anchors(BASE, qids, ids)
    items, prior = shortlist(base, parent, pool, probabilities)
    _, held, _ = benchmark()
    paired, nfit, review, _, title, _ = inputs(held)
    model, background, _ = get_model(review, title, paired, nfit, torch.device("cuda"))
    features = official_review_features(qids, review)
    descriptor, _ = title_score(model, background, features, title, items, torch.device("cuda"), False)
    member, applicable = pairs(base, parent, items, prior, descriptor, mode)
    selected = np.flatnonzero(applicable.any((1, 2)))
    catalog, reviews = (records(DATA / k) for k in ("catalog.json", "test_queries.json"))
    if not np.array_equal(ids, [p["item_id"] for p in catalog]) or not np.array_equal(qids, [r["query_id"] for r in reviews]):
        raise ValueError("Official review vote inputs changed order")
    assets = gpu_assets(catalog, [reviews[q] for q in selected])
    logits = vote_score(*assets, items[selected])
    result = base.copy()
    result[selected] = select(base[selected], items[selected], member[selected], applicable[selected], logits,
                              descriptor[selected], prior[selected])
    invariants(base, parent, result)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(submission=SUBMISSION.as_posix(), rows=len(qids), policy=mode, sha256=digest,
                changes_vs_v82=int((result != base).any(1).sum()), changed_queries_vs_v68=int((result != parent).any(1).sum()),
                kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    export(args.export) if args.export else evaluate()
