"""Restore v108 catalog positions and measure full-catalog candidate recovery."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from expanded_candidate_union import append_errors
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import validation
from prepare_long_cross import OUT as V102, SEED, save_npz
from retrieval_audit import describe, ranks_of, update_experiments


OUT = Path("outputs/v108_late_retrieval")
V110 = Path("outputs/v110_contextual_retrieval")
V103 = Path("outputs/v103_cross_swap/swap_predictions.npz")
COMMAND = "cache/context-env/Scripts/python.exe -B evaluate_late_retrieval.py"


def decode():
    with np.load(V102 / "mapping.npz", allow_pickle=False) as archived:
        mapping = dict(archived)
    catalog, ids, fit, _, qids = validation()
    if not np.array_equal(qids, mapping["qids"]):
        raise ValueError("The current catalog or query order differs from v102")
    group = {item: i for i, item in enumerate(ids)}
    labels = np.array([group[row["item_id"]] for row in fit])
    train, dev = next(GroupShuffleSplit(1, test_size=.05, random_state=SEED).split(fit, groups=labels))
    rng = np.random.default_rng(SEED)
    rng.permutation(train)
    rng.permutation(dev)
    order = rng.permutation(len(qids))
    products = rng.permutation(len(catalog))
    if not np.array_equal(order, mapping["held_order"]):
        raise ValueError("A reconstructed held order is incorrect")
    column = np.argsort(products)
    expected = mapping["held_items"][order]
    expected = np.where(expected >= 0, column[expected], -1)
    with np.load(V102 / "training_tokens.npz", allow_pickle=False) as transport:
        if not np.array_equal(expected, transport["held_items"]):
            raise ValueError("A reconstructed catalog permutation differs from the authorized payload")
    return qids, products, np.argsort(order), mapping["input_sha256"].item()


def union_measure(resident, retrieved, gold, cutoff):
    prior_hit = (resident[:, :cutoff] == gold[:, None]).any(1)
    new_hit = (retrieved[:, :cutoff] == gold[:, None]).any(1)
    return {"prior_oracle": float(prior_hit.mean()), "expanded_oracle": float((prior_hit | new_hit).mean()),
            "added_targets": int((new_hit & ~prior_hit).sum()), "maximum_size": 2*cutoff}


def evaluate(path, fine_tuned=False):
    out, version = (V110, "v110") if fine_tuned else (OUT, "v108")
    out.mkdir(parents=True, exist_ok=True)
    command = f"{COMMAND} {path}" + (" --fine-tuned" if fine_tuned else "")
    qids, products, order, fingerprint = decode()
    gold, expected, data = benchmark()
    if not np.array_equal(qids, expected):
        raise ValueError("The v103 comparison uses another validation fold")
    with np.load(path, allow_pickle=False) as remote, np.load(V103, allow_pickle=False) as baseline:
        if (remote["input_sha256"].item() != fingerprint or not np.array_equal(qids, baseline["qids"])):
            raise ValueError("V108 scores were made on another training archive")
        rankings = {}
        for key in ("ranks", "coarse"):
            items = remote[key][order]
            if items.shape != (len(qids), 300) or (items < 0).any() or (items >= len(products)).any():
                raise ValueError("Full-catalog retrieval returned an invalid slate")
            if any(len(set(row)) != 300 for row in items):
                raise ValueError("Full-catalog retrieval returned a duplicate candidate")
            rankings[key] = products[items].astype(np.int32)
        payload = {"qids": qids, "late": rankings["ranks"], "coarse": rankings["coarse"],
                   "scores": remote["scores"][order]}
        rows, errors, audit = [], [], {}
        source = "finetune_late_retrieval.py" if fine_tuned else "late_interaction_retriever.py"
        commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", source],
                                         text=True).strip()
        for name, ranking in rankings.items():
            label = "late" if name == "ranks" else "coarse"
            actual = ranks_of(ranking, gold)
            union = {str(k): union_measure(data["retained"], ranking, gold, k) for k in (100, 200, 300)}
            audit[label] = {"against_retained": union, "against_v103": {}}
            for view in PARTITIONS:
                anchor = baseline[f"{view}_v103_cross_swap_v95_relative_gain"]
                anchor_rank = ranks_of(anchor, gold)
                pool = baseline["pool"]
                base_hit = ((pool == gold[:, None]) & (baseline[f"{view}_probability"] > 0.)).any(1)
                by_depth = {}
                for depth in (100, 200, 300):
                    found = actual <= depth
                    by_depth[str(depth)] = {
                        "recoverable_v103_misses": int((found & (anchor_rank > 10)).sum()),
                        "added_outside_v103_candidates": int((found & ~base_hit).sum()),
                        "expanded_oracle": float((base_hit | found).mean()),
                    }
                audit[label]["against_v103"][view] = by_depth
                tag = f"{version}_{label}_standalone"
                row = describe(tag, actual, 300, anchor_rank, view, "standalone_retrieval", command)
                row.update(git_commit=commit, baseline_version="v103", selected_epoch=int(remote["epoch"]),
                           gpu=remote["gpu"].item(), gpu_peak_allocated_mib=float(remote["gpu_mib"]),
                           inference_seconds=float(remote["seconds"]),
                           recovered_outside_retained_300=union["300"]["added_targets"],
                           **by_depth["300"])
                rows.append(row)
                errors.append((tag, view, qids, anchor_rank, actual))
                print(view, tag, "R@10/100/300", *(f"{row[f'r{k}']:.5f}" for k in (10, 100, 300)),
                      "new outside original slate", by_depth["300"]["added_outside_v103_candidates"], flush=True)
            print(label, "union R@300", union["300"]["expanded_oracle"], "new retained targets",
                  union["300"]["added_targets"], flush=True)
        save_npz(out / "predictions.npz", **payload)
        (out / "retrieval_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
        (out / "development.json").write_text(remote["history"].item()+"\n", encoding="utf-8")
        (out / "metrics.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
        append_errors(errors)
        update_experiments(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fine-tuned", action="store_true")
    args = parser.parse_args()
    evaluate(args.archive, args.fine_tuned)
