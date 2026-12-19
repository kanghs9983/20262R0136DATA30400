"""Build a submission from the validated cutoff and vote adjustments."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_submission import check
from cold_cutoff import OUT as COLD
from history_refinement import SUBMISSION as V23_CSV
from main import submit
from memory_expansion import swap
from metadata_allocation import DATA, V04
from review_pair_history import OUT as V23_PAIRS
from v04_rival_fusion import read_anchors
from vote_age import OUT as VOTES


OUT = Path("outputs/v24_cutoff_refinement")
SUBMISSION = Path("submission/v24_cutoff_refinement/2024320335_final.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold-cutoff", action="store_true")
    parser.add_argument("--adjust-votes", action="store_true")
    args = parser.parse_args()
    if not (args.cold_cutoff or args.adjust_votes):
        parser.error("Select at least one validated adjustment")
    with np.load(V23_PAIRS / "test_scores.npz") as saved:
        items, qids, known = (saved[key] for key in ("items", "qids", "known"))
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    anchors = read_anchors(V23_CSV, qids, ids)
    indexed = known[anchors]
    result = anchors.copy()
    changes = {"queries": len(result)}

    def check_order(saved):
        for key, expected in (("items", items), ("qids", qids), ("known", known)):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"The new scores do not match the v23 {key}")

    if args.cold_cutoff:
        with np.load(COLD / "test_selection.npz") as saved:
            check_order(saved)
            cold = saved["output"]
        if not np.array_equal(cold[indexed], anchors[indexed]):
            raise ValueError("The unindexed ranker changed an indexed slot")
        result = cold
        changes["cold_changes"] = int((cold != anchors).any(1).sum())
    if args.adjust_votes:
        with np.load(VOTES / "test_scores.npz") as saved:
            check_order(saved)
            updated = swap(saved["pool"], saved["ends"], result, known, saved["scores"], .015, compare_all=True)
        if not np.array_equal(updated[~indexed], result[~indexed]):
            raise ValueError("The adjusted votes changed an unindexed slot")
        changes["vote_changes"] = int((updated != result).any(1).sum())
        result = updated
    if not np.array_equal(known[result], indexed):
        raise ValueError("An adjustment changed the indexed/unindexed slot allocation")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    changes["changed"] = int((result != anchors).any(1).sum())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prediction_changes.json").write_text(json.dumps(changes, indent=2) + "\n", encoding="utf8")
    print(changes, flush=True)


if __name__ == "__main__":
    main()
