"""Audit whether v83 swaps still win after removing each review in turn."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from check_submission import check
from evidence_ablation_gate import model_inputs
from evidence_cross_encoder import pack_catalog, pack_reviews
from expanded_candidate_union import append_errors
from independent_reference_cascade import OUT as V82, SUBMISSION as V82_CSV
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA, validation
from main import records, submit
from portable_shared_slate import OUT as V83, SUBMISSION as V83_CSV
from retrieval_audit import V04, changes, describe, ranks_of, update_experiments
from shared_slate_recovery import model_and_tokenizer, passages
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v84_review_omission_veto")
SUBMISSION = Path("submission/v84_review_omission_veto/2024320335_final.csv")
COMMAND = "cache/context-env/Scripts/python.exe -B review_omission_veto.py"
POLICIES = ("stable_evidence", "contradiction_veto")


def alterations(before, after):
    delta = before != after
    if delta.sum(1).max() > 1:
        raise ValueError("Expected a single v83 change per query")
    rows, positions = np.nonzero(delta)
    return rows, positions, np.column_stack((before[rows, positions], after[rows, positions]))


@torch.inference_mode()
def omission_logits(catalog, reviews, products, tokenizer, model, device):
    title, docs, idf = catalog
    answer = np.empty((len(products), 6), np.float32)
    masks = np.r_[np.zeros((1, 5), bool), np.eye(5, dtype=bool)]
    for lo in range(0, len(products), 64):
        hi = min(lo+64, len(products))
        owner = products[lo:hi]
        view = passages(reviews[lo:hi], title, idf, owner)[0]
        for number, missing in enumerate(masks):
            excerpt = np.where(missing[None, :, None], tokenizer.pad_token_id, view)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(**model_inputs(tokenizer, excerpt, docs, owner, device)).logits[:, 0]
            answer[lo:hi, number] = np.diff(output.float().cpu().numpy().reshape(-1, 2), axis=1)[:, 0]
    return answer


def use_cache(tag, before, after, qids, items, rows, models):
    accepted, slots, products = alterations(before, after)
    path = OUT / f"{tag}_omission.npz"
    if path.exists():
        with np.load(path) as z:
            if not all(np.array_equal(z[k], v) for k, v in (("qids", qids[accepted]), ("slots", slots), ("products", products))):
                raise ValueError("Omission scores use a different set of channelled swaps")
            return accepted, slots, z["margins"], float(z["seconds"]), float(z["gpu"])
    tokenizer, model, device = models
    print(tag, "measuring five review omissions on", len(products), "swap proposals", flush=True)
    start = time.perf_counter()
    catalog = pack_catalog(tokenizer, items)
    review = pack_reviews(tokenizer, [rows[q] for q in accepted])
    torch.cuda.reset_peak_memory_stats()
    margins = omission_logits(catalog, review, products, tokenizer, model, device)
    seconds = time.perf_counter()-start
    gpu = torch.cuda.max_memory_allocated()/2**20
    np.savez_compressed(path, qids=qids[accepted], slots=slots, products=products, margins=margins, seconds=seconds, gpu=gpu)
    return accepted, slots, margins, seconds, gpu


def select(before, after, q, slots, margins, method):
    full, alternate = margins[:, 0], margins[:, 1:]
    if method == "stable_evidence":
        keep = (full > 0) & ((alternate >= 0).sum(1) >= 4) & (alternate.min(1) >= -.30)
    else:
        keep = ((alternate < 0).sum(1) <= 2) & (alternate.min(1) >= -.65)
    result = before.copy()
    result[q[keep], slots[keep]] = after[q[keep], slots[keep]]
    return result


def models():
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment for review omission")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    tokenizer, model = model_and_tokenizer(device)
    return tokenizer, model, device


def evaluate():
    gold, qids, _ = benchmark()
    catalog, _, _, reviews, order = validation()
    if not np.array_equal(order, qids):
        raise ValueError("Review omission switched the held query order")
    encoder = models()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, analysis, predictions = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as base, np.load(V82 / "predictions.npz") as old, \
         np.load(V83 / "predictions.npz") as adapted:
        if not all(np.array_equal(z["qids"], qids) for z in (base, old, adapted)):
            raise ValueError("Review omission does not use the fixed query IDs")
        for view in PARTITIONS:
            reference = base[f"{view}_v68_reference_only_pool"]
            anchor = old[f"{view}_v82_combined"]
            challenger = adapted[f"{view}_v83_both_passages"]
            q, slots, margin, elapsed, gpu = use_cache(view, anchor, challenger, qids, catalog, reviews, encoder)
            before, last = (ranks_of(ranked, gold) for ranked in (anchor, challenger))
            cover = (last <= 10) | (before <= 10)
            for method in POLICIES:
                result = select(anchor, challenger, q, slots, margin, method)
                rank = ranks_of(result, gold)
                key = "v84_"+method
                row = describe(key, rank, 10, before, view, "validation", COMMAND, candidate_hit=cover)
                row.update(baseline_version="v82", candidate_union_oracle=float(cover.mean()),
                           inference_seconds=elapsed, gpu_peak_allocated_mib=gpu,
                           swaps=int((result != anchor).sum()), delta_hits_vs_v83=changes(rank, last)["delta_hits"],
                           delta_hits_vs_v68=changes(rank, ranks_of(reference, gold))["delta_hits"],
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                analysis.append((key, view, qids, before, rank))
                predictions[f"{view}_{key}"] = result
                print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "vs v83", row["delta_hits_vs_v83"], "swaps", row["swaps"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    append_errors(analysis)
    update_experiments(logs)


def verify(csv, root):
    manifest = json.loads((root / "submission_check.json").read_text(encoding="utf-8"))
    with csv.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("An official starting file differs from its validation manifest")


def export(method):
    rows = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    selected = [r for r in rows if r["experiment"] == "v84_"+method]
    if len(selected) != 2 or not all(r["delta_hits"] > 0 and r["delta_hits_vs_v83"] >= 0 for r in selected):
        raise ValueError("Review omission must preserve paired gains and improve the v83 comparison")
    verify(V82_CSV, V82)
    verify(V83_CSV, V83)
    with np.load(V04 / "test_features.npz") as z:
        ids, qids = z["item_ids"], z["query_ids"]
    anchor, challenger = (read_anchors(p, qids, ids) for p in (V82_CSV, V83_CSV))
    catalog, reviews = (records(DATA / p) for p in ("catalog.json", "test_queries.json"))
    if not np.array_equal(ids, [r["item_id"] for r in catalog]) or not np.array_equal(qids, [r["query_id"] for r in reviews]):
        raise ValueError("The official test text order changed")
    q, slots, margin, _, _ = use_cache("test", anchor, challenger, qids, catalog, reviews, models())
    result = select(anchor, challenger, q, slots, margin, method)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), sha256=digest, rows=len(qids), policy=method,
                  changes_vs_v82=int((result != anchor).sum()), vetoed_v83_changes=int((result != challenger).sum()),
                  kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    export(args.export) if args.export else evaluate()
