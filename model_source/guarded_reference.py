"""Keep reference-attention edits supported by both existing review scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from candidate_graph import SUBMISSION as V25_CSV
from check_submission import check
from main import submit
from metadata_allocation import DATA, V04
from reference_attention import OUT as ATTENTION, SUBMISSION as V26_CSV
from review_pair_history import OUT as PAIRS
from v04_rival_fusion import read_anchors
from vote_age import OUT as VOTES


OUT = Path("outputs/v27_guarded_reference")
SUBMISSION = Path("submission/v27_guarded_reference/2024320335_final.csv")


def proposal_indices(anchor, proposal, known, pool, ends):
    rows, columns = np.nonzero(anchor != proposal)
    old_ids, new_ids = anchor[rows, columns], proposal[rows, columns]
    if (len(ends) != len(anchor)+1 or not np.array_equal(known[anchor], known[proposal])
            or len(np.unique(rows)) != len(rows) or not known[old_ids].all()):
        raise ValueError("The proposals must swap at most one indexed candidate per query")
    catalog = len(known)
    candidate_keys = np.repeat(np.arange(len(anchor), dtype=np.int64), np.diff(ends))*catalog + pool

    def lookup(ids):
        keys = rows.astype(np.int64)*catalog + ids
        indices = np.searchsorted(candidate_keys, keys)
        if np.any(indices >= len(pool)) or not np.array_equal(candidate_keys[indices], keys):
            raise ValueError("A proposed product is missing from its indexed pool")
        return indices

    return rows, columns, lookup(old_ids), lookup(new_ids)


def keep_proposals(old, new, base, paired, floor, lift):
    return ((base[new] > base[old]+lift) & (paired[new] > paired[old]+lift)
            & (base[new] >= floor) & (paired[new] >= floor))


def evaluate():
    report = {}
    with np.load(ATTENTION / "oof_proposals.npz") as saved:
        gold = saved["gold"]
        folds = list(GroupKFold(4).split(gold, groups=gold))
        for name in ("main", "alternate"):
            anchor, proposal, known, pool, ends, base, paired = (saved[name+"_"+key] for key in
                ("anchor", "candidate", "known", "pool", "ends", "base", "paired"))
            rows, columns, old, new = proposal_indices(anchor, proposal, known, pool, ends)
            before = (anchor == gold[:, None]).any(1) & known[gold]
            unfiltered = (proposal == gold[:, None]).any(1) & known[gold]
            trials = {}
            for floor in (0., .001, .003, .005, .01, .015, .02):
                for lift in (0., .001, .003, .005):
                    keep = keep_proposals(old, new, base, paired, floor, lift)
                    result = anchor.copy()
                    result[rows[keep], columns[keep]] = proposal[rows[keep], columns[keep]]
                    hit = (result == gold[:, None]).any(1) & known[gold]
                    trials[f"{floor}/{lift}"] = {"accepted": int(keep.sum()), "delta": int(hit.sum()-before.sum()),
                        "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                        "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
            report[name] = {"v25_hits": int(before.sum()), "v26_hits": int(unfiltered.sum()),
                            "v26_proposals": len(rows), "trials": trials}
            print(name, len(rows), sorted(trials.items(), key=lambda t: (-t[1]["delta"], t[1]["lost"]))[:5], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def test_inputs():
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(VOTES / "test_scores.npz") as votes, np.load(PAIRS / "test_scores.npz") as pairs:
        for key in ("items", "qids", "known", "pool", "ends"):
            if not np.array_equal(votes[key], pairs[key]):
                raise ValueError(f"The older score files disagree on {key}")
        qids, known, pool, ends, base = (votes[k] for k in ("qids", "known", "pool", "ends", "scores"))
        paired = pairs["paired"]
    anchor, proposal = (read_anchors(path, qids, ids) for path in (V25_CSV, V26_CSV))
    return qids, ids, anchor, proposal, known, pool, ends, base, paired


def export(floor, lift, audit):
    qids, ids, anchor, proposal, known, pool, ends, base, paired = test_inputs()
    rows, columns, old, new = proposal_indices(anchor, proposal, known, pool, ends)
    report = {"queries": len(qids), "v26_proposals": len(rows),
              "v24_agrees": int((base[new] > base[old]).sum()),
              "v23_agrees": int((paired[new] > paired[old]).sum()),
              "both_agree": int(keep_proposals(old, new, base, paired, 0., 0.).sum())}
    if audit:
        report["counts"] = {f"{f}/{g}": int(keep_proposals(old, new, base, paired, f, g).sum())
                            for f in (0., .001, .003, .005, .01, .015, .02) for g in (0., .001, .003, .005)}
        (OUT / "test_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        return
    keep = keep_proposals(old, new, base, paired, floor, lift)
    result = anchor.copy()
    result[rows[keep], columns[keep]] = proposal[rows[keep], columns[keep]]
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    report.update(changed=int(keep.sum()), floor=floor, lift=lift)
    (OUT / "prediction_changes.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-test", action="store_true")
    mode.add_argument("--export-test", action="store_true")
    parser.add_argument("--floor", type=float, default=.003)
    parser.add_argument("--lift", type=float, default=.001)
    args = parser.parse_args()
    if not (0 <= args.floor <= 1 and 0 <= args.lift <= 1):
        parser.error("The probability floor and lift must be between zero and one")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.audit_test or args.export_test:
        export(args.floor, args.lift, args.audit_test)
    else:
        evaluate()


if __name__ == "__main__":
    main()
