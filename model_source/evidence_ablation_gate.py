"""Check candidate-specific review evidence by removing it from a shared cross-encoder input."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from boundary_posterior import OUT as V72
from evidence_cross_encoder import (CHECKPOINT, DOC_TOKENS, OUT as V30, PAIR_TOKENS, WINDOW,
                                    pack_catalog, pack_reviews)
from expanded_candidate_union import append_errors
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import validation
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v73_evidence_ablation")
COMMAND = "cache/context-env/Scripts/python.exe -B evidence_ablation_gate.py"
METHODS = ("causal_gate", "shared_passage_control")


def propose(anchor, pool, probabilities):
    slate = np.full((len(anchor), 2, 2), -1, np.int32)
    gain = np.zeros(slate.shape[:2], np.float32)
    for q, row in enumerate(pool):
        membership = row[:, None] == anchor[q]
        new = np.flatnonzero((row >= 0) & ~membership.any(1))
        old = np.flatnonzero(membership[:, 5:].any(1))
        priority = probabilities[q]
        a = new[np.argsort(-priority[new], kind="stable")[:2]]
        b = old[np.argsort(priority[old], kind="stable")[:2]]
        valid = (priority[a]-priority[b] >= .009) & (priority[a] >= .022)
        slate[q, :valid.sum()] = np.column_stack((row[b[valid]], row[a[valid]]))
        gain[q, :valid.sum()] = priority[a[valid]]-priority[b[valid]]
    return slate, gain


def shared_tokens(tokens, products, title, idf):
    matched = [(tokens[..., None] == title[products[:, i], None, None, :]).any(-1) for i in range(2)]
    weight = idf[tokens]*(.07+.30*(matched[0] | matched[1])+.63*(matched[0] != matched[1]))
    mass = np.pad(weight, ((0, 0), (0, 0), (1, 0))).cumsum(2)
    start = (mass[..., WINDOW:]-mass[..., :-WINDOW]).argmax(2)
    shared = np.take_along_axis(tokens, start[..., None]+np.arange(WINDOW), axis=2)
    matches = [(shared[..., None] == title[products[:, i], None, None, :]).any(-1) for i in range(2)]
    rare = idf[shared] >= 3.7
    old_only = matches[0] & ~matches[1] & rare
    new_only = matches[1] & ~matches[0] & rare
    return shared, old_only, new_only


def model_inputs(tokenizer, query, docs, products, device):
    shape = (len(query), 2, PAIR_TOKENS)
    matrix = np.full(shape, tokenizer.pad_token_id, dtype=np.int32)
    matrix[:, :, 0] = tokenizer.cls_token_id
    end = 1+5*(WINDOW+1)
    spans = matrix[:, :, 1:end].reshape(len(query), 2, 5, WINDOW+1)
    spans[..., :WINDOW] = query[:, None]
    spans[..., WINDOW] = tokenizer.sep_token_id
    matrix[:, :, end:end+DOC_TOKENS] = docs[products]
    matrix[:, :, end+DOC_TOKENS] = tokenizer.sep_token_id
    ids = torch.as_tensor(matrix.reshape(-1, PAIR_TOKENS), device=device, dtype=torch.long)
    kind = torch.zeros_like(ids)
    kind[:, end:] = 1
    return dict(input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id), token_type_ids=kind)


@torch.inference_mode()
def score(model, tokenizer, device, title, docs, idf, reviews, slate):
    rows, cols = np.nonzero(slate[..., 0] >= 0)
    result = np.full((*slate.shape[:2], 5), np.nan, np.float32)
    for start in range(0, len(rows), 64):
        q, s = rows[start:start+64], cols[start:start+64]
        products = slate[q, s]
        shared, old_only, new_only = shared_tokens(reviews[q], products, title, idf)
        masked = [(shared if mask is None else np.where(mask, tokenizer.mask_token_id, shared))
                  for mask in (None, old_only, new_only)]
        scores = []
        for evidence in masked:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**model_inputs(tokenizer, evidence, docs, products, device)).logits[:, 0]
            scores.append(np.diff(logits.float().cpu().numpy().reshape(-1, 2), axis=1).ravel())
        result[q, s] = np.column_stack((*scores, old_only.any(2).sum(1), new_only.any(2).sum(1)))
    return result


def revise(anchor, slate, gains, evidence, method):
    full, no_old, no_new, _, supports = np.moveaxis(evidence, -1, 0)
    if method == "causal_gate":
        permitted = (full >= .16) & (full-no_new >= .12) & (supports > 0) & (no_old-full >= -.14)
        priority = (full-no_new) + gains
    else:
        permitted = (full >= .54) & (gains >= .015)
        priority = full
    result = anchor.copy()
    for q in np.flatnonzero(permitted.any(1)):
        proposal = np.where(permitted[q], priority[q], -np.inf).argmax()
        old, new = slate[q, proposal]
        result[q, result[q] == old] = new
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, _ = benchmark()
    catalog, _, _, rows, order = validation()
    if not np.array_equal(order, qids):
        raise ValueError("Evidence ablation uses another validation order")
    device = torch.device("cuda")
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True)
    state = torch.load(V30 / "minilm.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"])
    model.to(device).eval()
    title, docs, idf = pack_catalog(tokenizer, catalog)
    reviews = pack_reviews(tokenizer, rows)
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, diffs, outputs = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as base, np.load(V72 / "predictions.npz") as scores:
        if not all(np.array_equal(z["qids"], qids) for z in (base, scores)):
            raise ValueError("The ablation candidates use a different held split")
        for view in PARTITIONS:
            anchor = base[f"{view}_v68_reference_only_pool"]
            pool, probabilities = (scores[f"{view}_{k}"] for k in ("pool", "scores"))
            slate, gain = propose(anchor, pool, probabilities)
            cache = OUT / f"{view}_ablation.npz"
            if cache.exists():
                with np.load(cache) as z:
                    if not np.array_equal(z["slate"], slate) or not np.array_equal(z["qids"], qids):
                        raise ValueError("Cached ablation uses different candidate pairs")
                    evidence, seconds, gpu = z["evidence"], float(z["seconds"]), float(z["gpu"])
            else:
                print(view, int((slate[..., 0] >= 0).sum()), "pairs for three GPU interventions", flush=True)
                start = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                evidence = score(model, tokenizer, device, title, docs, idf, reviews, slate)
                seconds, gpu = time.perf_counter()-start, torch.cuda.max_memory_allocated()/2**20
                np.savez_compressed(cache, slate=slate, qids=qids, evidence=evidence, seconds=seconds, gpu=gpu)
            before = ranks_of(anchor, gold)
            cover = (before <= 10) | (slate[..., 1] == gold[:, None]).any(1)
            for method in METHODS:
                result = revise(anchor, slate, gain, evidence, method)
                rank = ranks_of(result, gold)
                if not np.array_equal(anchor[:, :5], result[:, :5]) or (result != anchor).sum(1).max() > 1:
                    raise ValueError("Ablation changed a protected slot")
                key = "v73_"+method
                record = describe(key, rank, 10, before, view, "validation", COMMAND, candidate_hit=cover)
                record.update(baseline_version="v68", candidate_union_oracle=float(cover.mean()),
                              gpu_peak_allocated_mib=gpu, inference_seconds=seconds,
                              swaps=int((result != anchor).sum()),
                              folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(record)
                diffs.append((key, view, qids, before, rank))
                outputs[f"{view}_{key}"] = result
                print(view, method, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **outputs)
    append_errors(diffs)
    update_experiments(logs)


if __name__ == "__main__":
    main()
