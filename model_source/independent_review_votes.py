"""Verify swaps with independent candidate preferences from each of the five reviews."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from boundary_posterior import OUT as V72
from check_submission import check
from competitive_query_ensemble import ranked_probability, scatter
from evidence_cross_encoder import pack_catalog, pack_reviews
from expanded_candidate_union import append_errors
from independent_reference_cascade import OUT as V82, SUBMISSION as BASE
from indexed_phrase_slot_ensemble import verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA, validation
from main import records, submit
from portable_recovery_cascade import production_posterior
from retrieval_audit import changes, describe, ranks_of, update_experiments
from review_cross_verifier import DOCUMENT_WIDTH, REVIEW_WIDTH, TITLE_WIDTH
from review_omission_veto import verify
from shared_slate_recovery import model_and_tokenizer
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v86_independent_review_votes")
SUBMISSION = Path("submission/v86_independent_review_votes/2024320335_final.csv")
COMMAND = "cache/context-env/Scripts/python.exe -B independent_review_votes.py"
POLICIES = ("majority", "residual")


def shortlist(base, parent, pool, probabilities):
    items = np.full((len(base), 8), -1, np.int32)
    for q, row in enumerate(pool):
        valid = row >= 0
        member = row[:, None] == base[q]
        drop = np.flatnonzero((member[:, 5:] & (base[q, 5:] == parent[q, 5:])).any(1) & (probabilities[q] <= .055))
        add = np.flatnonzero(valid & ~member.any(1) & (probabilities[q] >= .006))
        if not len(drop) or not len(add):
            continue
        a = add[np.argsort(-probabilities[q, add], kind="stable")[:4]]
        b = drop[np.argsort(probabilities[q, drop], kind="stable")[:4]]
        chosen = np.r_[row[b], row[a]]
        items[q, :len(chosen)] = chosen
    return items, scatter(items, pool, probabilities)


def common_reviews(tokens, titles, idf, slate):
    candidate = titles[slate.clip(min=0)]
    candidate = np.where((slate >= 0)[..., None], candidate, -1)
    matches = (tokens[..., None, None] == candidate[:, None, None]).any(-1).sum(-1)
    weights = idf[tokens]*(.20+.40*(matches > 0)+.40*(matches == 1))
    integral = np.pad(weights, ((0, 0), (0, 0), (1, 0))).cumsum(2)
    start = (integral[..., REVIEW_WIDTH:]-integral[..., :-REVIEW_WIDTH]).argmax(2)
    return np.take_along_axis(tokens, start[..., None]+np.arange(REVIEW_WIDTH), axis=2)


@torch.inference_mode()
def score(model, tokenizer, device, tokens, title, document, idf, slate):
    values = np.full((*slate.shape, 5), -np.inf, np.float32)
    separator = REVIEW_WIDTH+2
    width = separator+TITLE_WIDTH+1+DOCUMENT_WIDTH+1
    for lo in range(0, len(tokens), 64):
        hi = min(lo+64, len(tokens))
        rr, cc = np.nonzero(slate[lo:hi] >= 0)
        if not len(rr):
            continue
        passages = common_reviews(tokens[lo:hi], title, idf, slate[lo:hi])
        for first in range(0, len(rr), 32):
            r, c = rr[first:first+32], cc[first:first+32]
            products = slate[lo+r, c]
            pack = np.full((len(r), 5, width), tokenizer.pad_token_id, np.int32)
            pack[:, :, 0] = tokenizer.cls_token_id
            pack[:, :, 1:separator-1] = passages[r]
            pack[:, :, separator-1] = tokenizer.sep_token_id
            pack[:, :, separator:separator+TITLE_WIDTH] = title[products, None, :TITLE_WIDTH]
            pack[:, :, separator+TITLE_WIDTH] = tokenizer.sep_token_id
            pack[:, :, separator+TITLE_WIDTH+1:-1] = document[products, None, :DOCUMENT_WIDTH]
            pack[:, :, -1] = tokenizer.sep_token_id
            ids = torch.as_tensor(pack.reshape(-1, width), device=device, dtype=torch.long)
            kind = torch.zeros_like(ids)
            kind[:, separator:] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id), token_type_ids=kind).logits[:, 0]
            values[lo+r, c] = output.float().cpu().numpy().reshape(-1, 5)
        if hi % 1600 == 0:
            print("Independent review votes", hi, "/", len(tokens), flush=True)
    return values


def review_support(scores):
    n, width, views = scores.shape
    p = ranked_probability(scores.transpose(0, 2, 1).reshape(n*views, width), 1.2).reshape(n, views, width)
    log_p = np.log(p.clip(min=1e-8))
    entropy = -(p*log_p).sum(2)
    count = np.isfinite(scores[..., 0]).sum(1).clip(min=2)
    concentration = 1-entropy/np.log(count)[:, None]
    weights = (.25+.75*concentration.clip(0, 1))
    weights /= weights.sum(1, keepdims=True)
    return p.transpose(0, 2, 1), weights


def revise(base, parent, items, prior, scores, mode):
    supported, weight = review_support(scores)
    result = base.copy()
    for q, row in enumerate(items):
        member = row[:, None] == base[q]
        a = np.flatnonzero((row >= 0) & ~member.any(1))
        b = np.flatnonzero((member[:, 5:] & (base[q, 5:] == parent[q, 5:])).any(1))
        if not len(a) or not len(b):
            continue
        a, b = np.meshgrid(a, b)
        gap = scores[q, a]-scores[q, b]
        posterior = prior[q, a]-prior[q, b]
        vote = ((supported[q, a]-supported[q, b])*weight[q]).sum(2)
        wins = (gap >= .12).sum(2)
        if mode == "majority":
            permit = (wins >= 4) & (vote >= .038) & (posterior >= -.003)
        else:
            permit = (wins >= 3) & (vote >= .022) & (posterior >= .006) & (gap.min(2) > -1.20)
        if permit.any():
            choose = np.unravel_index(np.where(permit, vote+2*posterior, -np.inf).argmax(), permit.shape)
            result[q, member[b[choose]].argmax()] = row[a[choose]]
    return result


def gpu_assets(catalog, reviews):
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    tokenizer, model = model_and_tokenizer(device)
    return model, tokenizer, device, pack_reviews(tokenizer, reviews), *pack_catalog(tokenizer, catalog)


def compute(tag, items, qids, assets):
    path = OUT / f"{tag}_votes.npz"
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(z["qids"], qids) or not np.array_equal(z["items"], items):
                raise ValueError("Cached review voting uses a different candidate set")
            return z["scores"], float(z["seconds"]), float(z["gpu"])
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(tag, int((items >= 0).sum()), "products with five independent review views", flush=True)
    values = score(*assets, items)
    elapsed = time.perf_counter()-start
    memory = torch.cuda.max_memory_allocated()/2**20
    np.savez_compressed(path, qids=qids, items=items, scores=values, seconds=elapsed, gpu=memory)
    return values, elapsed, memory


def invariants(base, parent, after):
    if (not np.array_equal(base[:, :5], after[:, :5]) or not np.array_equal(base[base != parent], after[base != parent])
            or (base != after).sum(1).max() > 1):
        raise ValueError("Review votes modified a protected product")


def evaluate():
    gold, qids, _ = benchmark()
    catalog, _, _, review, order = validation()
    if not np.array_equal(order, qids):
        raise ValueError("Held review order changed")
    assets = gpu_assets(catalog, review)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, predictions = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as v68, np.load(V82 / "predictions.npz") as v82, np.load(V72 / "predictions.npz") as saved:
        if not all(np.array_equal(x["qids"], qids) for x in (v68, v82, saved)):
            raise ValueError("Review voting requires identical held queries")
        for name in PARTITIONS:
            parent, base = v68[f"{name}_v68_reference_only_pool"], v82[f"{name}_v82_combined"]
            items, prior = shortlist(base, parent, saved[f"{name}_pool"], saved[f"{name}_scores"])
            values, elapsed, gpu = compute(name, items, qids, assets)
            before, champ = ranks_of(base, gold), ranks_of(parent, gold)
            candidate = (before <= 10) | (items == gold[:, None]).any(1)
            predictions[f"{name}_items"] = items
            predictions[f"{name}_prior"] = prior
            for mode in POLICIES:
                after = revise(base, parent, items, prior, values, mode)
                invariants(base, parent, after)
                rank = ranks_of(after, gold)
                key = "v86_"+mode
                row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=candidate)
                row.update(baseline_version="v82", candidate_union_oracle=float(candidate.mean()),
                           inference_seconds=elapsed, gpu_peak_allocated_mib=gpu, swaps=int((after != base).sum()),
                           delta_hits_vs_v68=changes(rank, champ)["delta_hits"],
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                comparisons.append((key, name, qids, before, rank))
                predictions[f"{name}_{key}"] = after
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"], "swaps", row["swaps"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    append_errors(comparisons)
    update_experiments(logs)


def test_vote_inputs():
    verify_submission_hashes(CHAMPION)
    verify(BASE, V82)
    ids, qids, parent, pool, posterior = production_posterior()
    anchor = read_anchors(BASE, qids, ids)
    catalog, rows = (records(DATA / file) for file in ("catalog.json", "test_queries.json"))
    if not np.array_equal(ids, [p["item_id"] for p in catalog]) or not np.array_equal(qids, [row["query_id"] for row in rows]):
        raise ValueError("Official vote inputs changed order")
    items, priors = shortlist(anchor, parent, pool, posterior)
    active = np.flatnonzero((items >= 0).any(1))
    inferred, seconds, gpu = compute("test", items[active], qids[active], gpu_assets(catalog, [rows[i] for i in active]))
    return ids, qids, parent, anchor, items, priors, active, inferred, seconds, gpu


def export(mode):
    logs = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    chosen = [r for r in logs if r["experiment"] == "v86_"+mode]
    if len(chosen) != 2 or not all(r["delta_hits"] > 0 for r in chosen):
        raise ValueError("The vote rule must improve both held views against v82")
    ids, qids, parent, anchor, items, priors, active, inferred, seconds, gpu = test_vote_inputs()
    final = anchor.copy()
    final[active] = revise(anchor[active], parent[active], items[active], priors[active], inferred, mode)
    invariants(anchor, parent, final)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[final])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest, policy=mode,
                  changes_vs_v82=int((final != anchor).any(1).sum()), changed_queries_vs_v68=int((final != parent).any(1).sum()),
                  inference_seconds=seconds, gpu_peak_allocated_mib=gpu, kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    export(args.export) if args.export else evaluate()
