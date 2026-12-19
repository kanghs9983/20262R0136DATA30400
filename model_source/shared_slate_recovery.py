"""Compare every borderline product on two common sets of review passages."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from boundary_posterior import OUT as V72
from boundary_recovery_portfolio import OUT as V75
from competitive_query_ensemble import scatter
from evidence_cross_encoder import CHECKPOINT, DOC_TOKENS, OUT as V30, PAIR_TOKENS, WINDOW, pack_catalog, pack_reviews
from expanded_candidate_union import append_errors
from indexed_coverage_reranker import OUT as V71
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import validation
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v81_shared_slate_recovery")
COMMAND = "cache/context-env/Scripts/python.exe -B shared_slate_recovery.py"
POLICIES = ("both_passages", "catalog_first")
V82 = Path("outputs/v82_independent_reference_cascade")


def nominate(anchor, starting, pool, posterior, refs, learned):
    ids = np.full((len(anchor), 12), -1, np.int32)
    for q, row in enumerate(pool):
        current = anchor[q]
        residents = current[5:][current[5:] == starting[q, 5:]]
        available = ~np.isin(row, current) & (row >= 0) & (posterior[q] >= .005)
        eligible = np.flatnonzero(available)
        strong = row[eligible[np.argsort(-posterior[q, eligible], kind="stable")[:5]]]
        other = np.flatnonzero((refs[q] >= 0) & ~np.isin(refs[q], np.r_[current, strong]))
        alternate = refs[q, other[np.argsort(-learned[q, other], kind="stable")[:2]]]
        if len(residents) and (len(strong) or len(alternate)):
            candidates = np.r_[residents, strong, alternate]
            ids[q, :len(candidates)] = candidates
    return ids


def passages(review, title, idf, items):
    terms = title[items.clip(min=0)]
    terms = np.where((items >= 0)[..., None], terms, -1)
    freq = (review[:, :, :, None, None] == terms[:, None, None, :, :]).any(4).sum(3)
    weight = idf[review]
    # The alternate view uses less-common titles but never depends on which product is scored.
    selected = []
    for weights in (weight*(.08+np.log1p(freq)), weight*(.22+(freq == 1))):
        integral = np.pad(weights, ((0, 0), (0, 0), (1, 0))).cumsum(2)
        first = (integral[:, :, WINDOW:]-integral[:, :, :-WINDOW]).argmax(2)
        selected.append(np.take_along_axis(review, first[..., None]+np.arange(WINDOW), axis=2))
    return selected


def needed_scores(anchor, parent, slate, prior):
    eligible = np.zeros(slate.shape, dtype=bool)
    for q, products in enumerate(slate):
        occupied = products[:, None] == anchor[q]
        old = np.flatnonzero((occupied[:, 5:] & (anchor[q, 5:] == parent[q, 5:])).any(1))
        new = np.flatnonzero((products >= 0) & ~occupied.any(1) & (prior[q] >= .009))
        allowed = prior[q, new, None]-prior[q, old] >= -.004
        eligible[q, new[allowed.any(1)]] = True
        eligible[q, old[allowed.any(0)]] = True
    return eligible


@torch.inference_mode()
def score(model, tokenizer, device, review, title, docs, idf, items, needed=None):
    if needed is None:
        needed = items >= 0
    answer = np.full((2, *items.shape), -np.inf, np.float32)
    for lo in range(0, len(review), 48):
        hi = min(lo+48, len(review))
        candidates = items[lo:hi]
        rows, cols = np.nonzero(needed[lo:hi])
        if not len(rows):
            continue
        token_views = passages(review[lo:hi], title, idf, candidates)
        for view, excerpts in enumerate(token_views):
            for start in range(0, len(rows), 128):
                sl = slice(start, start+128)
                rr, cc = rows[sl], cols[sl]
                product = candidates[rr, cc]
                pair = np.full((len(rr), PAIR_TOKENS), tokenizer.pad_token_id, np.int32)
                pair[:, 0] = tokenizer.cls_token_id
                boundary = 1+5*(WINDOW+1)
                review_block = pair[:, 1:boundary].reshape(len(rr), 5, WINDOW+1)
                review_block[:, :, :WINDOW] = excerpts[rr]
                review_block[:, :, WINDOW] = tokenizer.sep_token_id
                pair[:, boundary:boundary+DOC_TOKENS] = docs[product]
                pair[:, boundary+DOC_TOKENS] = tokenizer.sep_token_id
                ids = torch.as_tensor(pair, dtype=torch.long, device=device)
                token_type = torch.zeros_like(ids)
                token_type[:, boundary:] = 1
                with torch.autocast("cuda", dtype=torch.float16):
                    score = model(input_ids=ids, token_type_ids=token_type, attention_mask=ids.ne(tokenizer.pad_token_id)).logits[:, 0]
                answer[view, lo+rr, cc] = score.float().cpu().numpy()
        if hi % 1200 == 0:
            print("Shared passage queries", hi, "/", len(review), flush=True)
    return answer


def revise(anchor, starting, slate, probabilities, scores, policy):
    result = anchor.copy()
    for q in range(len(anchor)):
        row = slate[q]
        occupied = row[:, None] == anchor[q]
        drop = np.flatnonzero((occupied[:, 5:] & (anchor[q, 5:] == starting[q, 5:])).any(1))
        add = np.flatnonzero((row >= 0) & ~occupied.any(1) & (probabilities[q] >= .009))
        if not len(drop) or not len(add):
            continue
        a, b = np.meshgrid(add, drop)
        left, right = scores[:, q, a], scores[:, q, b]
        available = (np.isfinite(left) & np.isfinite(right)).all(0)
        margin = np.zeros(left.shape, np.float32)
        np.subtract(left, right, out=margin, where=available[None])
        prior = probabilities[q, a]-probabilities[q, b]
        if policy == "both_passages":
            permit = (margin.min(0) >= .42) & (prior >= -.001)
        else:
            permit = (margin.mean(0) >= .85) & (margin.min(0) >= .20) & (prior >= -.004)
        permit &= available
        if permit.any():
            best = np.unravel_index(np.where(permit, margin.min(0)+15*prior, -np.inf).argmax(), permit.shape)
            result[q, occupied[b[best]].argmax()] = row[a[best]]
    return result


def model_and_tokenizer(device):
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True)
    model.load_state_dict(torch.load(V30 / "minilm.pt", map_location="cpu", weights_only=True)["state"])
    return tokenizer, model.to(device).eval()


def main(portable=False):
    version, root, flag = ("v83", Path("outputs/v83_portable_shared_slate"), " --portable") if portable else ("v81", OUT, "")
    root.mkdir(parents=True, exist_ok=True)
    gold, qids, _ = benchmark()
    catalog, _, _, reviews, expected = validation()
    if not np.array_equal(qids, expected) or not torch.cuda.is_available():
        raise ValueError("The shared slate needs the fixed local benchmark and CUDA")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    tokenizer, model = model_and_tokenizer(device)
    title, docs, idf = pack_catalog(tokenizer, catalog)
    token = pack_reviews(tokenizer, reviews)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, errors, payload = [], [], {"qids": qids}
    with np.load((V82 if portable else V75) / "predictions.npz") as starting, np.load(V68 / "predictions.npz") as v68, \
         np.load(V71 / "predictions.npz") as v71, np.load(V72 / "predictions.npz") as v72:
        if not all(np.array_equal(z["qids"], qids) for z in (v68, v71, v72, starting)):
            raise ValueError("Shared slate nomination uses a different grouped split")
        for name in PARTITIONS:
            base = starting[f"{name}_v82_combined" if portable else f"{name}_v75_active"]
            parent = v68[f"{name}_v68_reference_only_pool"]
            pool, posterior = (v72[f"{name}_{k}"] for k in ("pool", "scores"))
            refs, learned = v71[f"{name}_items"], v71[f"{name}_learned"].mean(0)
            items = nominate(base, parent, pool, posterior, refs, learned)
            pairs = root / f"{name}_shared_scores.npz"
            priors = scatter(items, pool, posterior)
            if pairs.exists():
                with np.load(pairs) as z:
                    if not np.array_equal(z["qids"], qids) or not np.array_equal(z["items"], items):
                        raise ValueError("The shared passages were cached on other candidates")
                    logits, seconds, gpu = z["scores"], float(z["seconds"]), float(z["gpu"])
            else:
                needed = needed_scores(base, parent, items, priors)
                print(name, int(needed.sum()), "products in two common passage views", flush=True)
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                logits = score(model, tokenizer, device, token, title, docs, idf, items, needed)
                seconds, gpu = time.perf_counter()-start, torch.cuda.max_memory_allocated()/2**20
                np.savez_compressed(pairs, qids=qids, items=items, scores=logits, seconds=seconds, gpu=gpu)
            before = ranks_of(base, gold)
            coverage = (before <= 10) | ((items == gold[:, None]) & (priors >= .009)).any(1)
            for policy in POLICIES:
                after = revise(base, parent, items, priors, logits, policy)
                rank = ranks_of(after, gold)
                if not np.array_equal(after[base != parent], base[base != parent]) or (after != base).sum(1).max() > 1:
                    raise ValueError("Shared-slate reranking changed a protected product")
                key = version+"_"+policy
                row = describe(key, rank, 10, before, name, "validation", COMMAND+flag, candidate_hit=coverage)
                row.update(baseline_version="v82" if portable else "v75", candidate_union_oracle=float(coverage.mean()),
                           swaps=int((after != base).sum()), inference_seconds=seconds, gpu_peak_allocated_mib=gpu,
                           delta_hits_vs_v68=changes(rank, ranks_of(parent, gold))["delta_hits"],
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                errors.append((key, name, qids, before, rank))
                payload[f"{name}_{key}"] = after
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"], flush=True)
    (root / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(root / "predictions.npz", **payload)
    append_errors(errors)
    update_experiments(logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", action="store_true")
    main(parser.parse_args().portable)
