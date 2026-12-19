"""Verify a single v33 boundary proposal with two independent frozen cross-encoder views."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evidence_cross_encoder import CHECKPOINT, OUT as V30, pack_catalog, pack_reviews
from expanded_candidate_union import append_errors
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import OUT as V31, validation
from retrieval_audit import baseline, changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v48_review_cross_verifier")
REVIEW_WIDTH = 28
TITLE_WIDTH = 24
DOCUMENT_WIDTH = 28


def nominate(original, cached, data):
    slots = np.full((2, len(original)), -1, np.int8)
    pairs = np.full((2, len(original), 2), -1, np.int32)
    for p, name in enumerate(PARTITIONS):
        anchor, known = data[f"{name}_anchor"], data[f"{name}_known"]
        prior = cached[name][2]
        for i, candidates in enumerate(original):
            members = candidates[:, None] == anchor[i, None, :]
            raw = cached["cross"][i]
            available = ~known[candidates] & np.isfinite(raw) & (prior[i] > -1000)
            outside = np.flatnonzero(available & ~members.any(1))
            inside = np.flatnonzero(available & members[:, 5:].any(1))
            if not len(outside) or not len(inside):
                continue
            a, b = np.meshgrid(outside, inside)
            raw_gap, prior_gap = raw[a]-raw[b], prior[i, a]-prior[i, b]
            valid = (raw_gap >= .15) & (prior_gap >= -.18) & (prior[i, b] <= -.12)
            if valid.any():
                choice = np.unravel_index(np.where(valid, raw_gap.clip(max=3)+2*prior_gap, -np.inf).argmax(), valid.shape)
                pairs[p, i] = (candidates[b[choice]], candidates[a[choice]])
                slots[p, i] = members[b[choice]].argmax()
    return pairs, slots


def get_cross(qids, gold, original):
    with np.load(V30 / "valid_scores.npz") as old, np.load(V31 / "expanded_cross.npz") as wider:
        if not (np.array_equal(old["items"], original) and np.array_equal(old["gold"], gold)
                and np.array_equal(wider["qids"], qids)):
            raise ValueError("Frozen cross scores use other grouped validation candidates")
        return np.where(wider["additional"], wider["scores"], np.where(old["selected"], old["scores"], -np.inf))


def pick_views(tokens, idf):
    # Pick passages using corpus rarity alone. Each product receives the same query view.
    weight = idf[tokens]
    scanned = np.pad(weight, ((0, 0), (0, 0), (1, 0))).cumsum(2)
    window = scanned[..., REVIEW_WIDTH:] - scanned[..., :-REVIEW_WIDTH]
    best = window.argmax(2)
    quality = np.take_along_axis(window, best[..., None], axis=2)[..., 0]
    order = np.argsort(-quality, axis=1, kind="stable")[:, :2]
    chunks = np.take_along_axis(tokens, best[..., None]+np.arange(REVIEW_WIDTH), axis=2)
    return np.take_along_axis(chunks, order[..., None], axis=1)


def view_inputs(tokenizer, passages, title, document, query, item, device):
    sep, pad, cls = tokenizer.sep_token_id, tokenizer.pad_token_id, tokenizer.cls_token_id
    separator = REVIEW_WIDTH+2
    width = separator+TITLE_WIDTH+1+DOCUMENT_WIDTH+1
    packed = np.full((len(query), 2, width), pad, np.int32)
    packed[:, :, 0] = cls
    packed[:, :, 1:separator-1] = passages[query]
    packed[:, :, separator-1] = sep
    packed[:, :, separator:separator+TITLE_WIDTH] = title[item, None, :TITLE_WIDTH]
    packed[:, :, separator+TITLE_WIDTH] = sep
    packed[:, :, separator+TITLE_WIDTH+1:-1] = document[item, None, :DOCUMENT_WIDTH]
    packed[:, :, -1] = sep
    ids = torch.as_tensor(packed.reshape(-1, width), dtype=torch.long, device=device)
    group = torch.zeros_like(ids)
    group[:, separator:] = 1
    return {"input_ids": ids, "token_type_ids": group, "attention_mask": ids.ne(pad)}


@torch.inference_mode()
def score_views(model, tokenizer, passages, title, document, query, item):
    result = np.empty((len(query), 2), np.float32)
    device = next(model.parameters()).device
    batch_size = 96 if device.type == "cuda" else 48
    for start in range(0, len(query), batch_size):
        section = slice(start, start+batch_size)
        q, d = query[section], item[section]
        inputs = view_inputs(tokenizer, passages, title, document, q, d, device)
        score = model(**inputs).logits[:, 0]
        result[section] = score.cpu().numpy().reshape(-1, 2)
        if start and start % (batch_size*20) == 0:
            print("v48 scored", min(start+batch_size, len(query)), "/", len(query), "candidate pairs", flush=True)
    return result


def run_model(pairs, qids, gold, catalog_size):
    keys = np.arange(len(qids))[None, :, None]*catalog_size + pairs
    unique, inverse = np.unique(keys[pairs >= 0], return_inverse=True)
    active, candidate = unique//catalog_size, unique%catalog_size
    if not len(unique):
        return np.full((*pairs.shape, 2), np.nan, np.float32), 0., 0, "no proposals", 0.
    cache = OUT / "views.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if not np.array_equal(saved["qids"], qids) or not np.array_equal(saved["pair_keys"], unique):
                raise ValueError("Cached single-review scores use other pairs")
            scores, elapsed = saved["scores"], float(saved["seconds"])
            hardware, peak = str(saved["device"]), float(saved["peak_mib"])
    else:
        started = time.perf_counter()
        catalog, ids, train, held, actual = validation()
        if not np.array_equal(actual, qids) or len(catalog) != catalog_size:
            raise ValueError("Validation text does not match the candidate archive")
        lookup = {item: i for i, item in enumerate(ids)}
        fit = np.asarray([lookup[row["item_id"]] for row in train])
        if np.intersect1d(fit, gold).size:
            raise ValueError("The reused checkpoint training products overlap validation")
        saved = torch.load(V30 / "minilm.pt", map_location="cpu", weights_only=True)
        if not np.array_equal(saved["fit"].numpy(), fit):
            raise ValueError("Checkpoint trained with another product split")
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True)
        model.load_state_dict(saved["state"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hardware = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.cuda.reset_peak_memory_stats()
        model.to(device).eval()
        title, docs, idf = pack_catalog(tokenizer, catalog)
        local_q, q_index = np.unique(active, return_inverse=True)
        views = pick_views(pack_reviews(tokenizer, [held[i] for i in local_q]), idf)
        print("v48 scoring", len(unique), "pairs over two local review views on", hardware, flush=True)
        scores = score_views(model, tokenizer, views, title, docs, q_index, candidate)
        elapsed = time.perf_counter()-started
        peak = torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else 0.
        np.savez_compressed(cache, qids=qids, pair_keys=unique, scores=scores, seconds=elapsed,
                            device=hardware, peak_mib=peak)
    aligned = np.full((*pairs.shape, 2), np.nan, np.float32)
    aligned[pairs >= 0] = scores[inverse]
    return aligned, elapsed, len(unique)*2, hardware, peak


def evaluate(data, qids, gold, pairs, slots, views, elapsed, inference_pairs, hardware, peak):
    logs, comparisons, output = [], [], {"qids": qids, "pairs": pairs, "slots": slots}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for p, name in enumerate(PARTITIONS):
        anchor, known = (data[f"{name}_{key}"] for key in ("anchor", "known"))
        before = ranks_of(anchor, gold)
        active = slots[p] >= 0
        q = np.flatnonzero(active)
        challenger = pairs[p, :, 1]
        potential = int(((before > 10) & (challenger == gold)).sum())
        risk = int(((before <= 10) & (pairs[p, :, 0] == gold)).sum())
        gains = views[p, :, 1]-views[p, :, 0]
        for label, mask in (("raw_control", active), ("two_review_agreement", (gains >= .20).all(1)),
                            ("review_rescue", (gains.max(1) >= 1.15) & (gains.min(1) >= -.20))):
            key = f"v48_{label}"
            selected = q[mask[q]]
            revised = anchor.copy()
            revised[selected, slots[p, selected]] = challenger[selected]
            if not np.array_equal(known[revised], known[anchor]) or not np.array_equal(anchor[:, :5], revised[:, :5]):
                raise ValueError("Verifier moved a protected slot")
            rank = ranks_of(revised, gold)
            record = describe(key, rank, 10, before, name, "validation", "cache/context-env/Scripts/python.exe -B review_cross_verifier.py",
                              candidate_hit=(before <= 10) | (challenger == gold))
            record.update(baseline_version="v33", nominations=len(q), swaps=len(selected), controllable_misses=potential,
                          risk_hits=risk, candidate_union_oracle=float(((before <= 10) | (challenger == gold)).mean()),
                          train_seconds=0., inference_seconds=elapsed, per_review_pair_count=inference_pairs,
                          execution_device=hardware, gpu_peak_allocated_mib=peak,
                          folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
            logs.append(record)
            comparisons.append((key, name, qids, before, rank))
            output[f"{name}_{key}"] = revised
            print(name, key, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"],
                  "nominations/potential", len(q), potential, flush=True)
    np.savez_compressed(OUT / "predictions.npz", **output)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    gold, qids, data = benchmark()
    original, _, _, cached = baseline()
    cached["cross"] = get_cross(qids, gold, original)
    pairs, slots = nominate(original, cached, data)
    for p, name in enumerate(PARTITIONS):
        proposed = slots[p] >= 0
        available = (pairs[p, :, 1] == gold) & (ranks_of(data[f"{name}_anchor"], gold) > 10)
        print(name, "v48 proposals", int(proposed.sum()), "possible new hits", int(available.sum()), flush=True)
    catalog_size = len(data["main_known"])
    views, elapsed, per_review_count, hardware, peak = run_model(pairs, qids, gold, catalog_size)
    evaluate(data, qids, gold, pairs, slots, views, elapsed, per_review_count, hardware, peak)


if __name__ == "__main__":
    main()
