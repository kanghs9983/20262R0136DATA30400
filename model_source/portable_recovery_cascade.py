"""Reproduce a same-input subset of v75 and export it against the preserved v68 CSV."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from boundary_posterior import OUT as V72, adjust, assemble, train, validation_cases
from boundary_recovery_portfolio import OUT as V75, combine
from check_submission import check
from evidence_ablation_gate import OUT as V73, propose, revise
from expanded_candidate_union import append_errors
from indexed_phrase_slot_ensemble import verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import records, submit
from portable_boundary_posterior import phrase_inputs
from portfolio_test_retrieval import OUT as TEST_FEATURES
from retrieval_audit import V04, changes, describe, ranks_of, update_experiments
from slot_allocation import OUT as TEST_MEMORY
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v79_portable_recovery_cascade")
SUBMISSION = Path("submission/v79_portable_recovery_cascade/2024320335_final.csv")
COMMAND = "cache/context-env/Scripts/python.exe -B portable_recovery_cascade.py"
POLICIES = ("one_guarded", "three_active", "cascade")


def evaluate():
    gold, qids, _ = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons, saved = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as v68, np.load(V72 / "predictions.npz") as v72, \
         np.load(V73 / "predictions.npz") as v73, np.load(V75 / "predictions.npz") as v75:
        if not all(np.array_equal(z["qids"], qids) for z in (v68, v72, v73, v75)):
            raise ValueError("The cascade archives do not align with the measured queries")
        for view in PARTITIONS:
            baseline = v68[f"{view}_v68_reference_only_pool"]
            diagnostic = ranks_of(v75[f"{view}_v75_active"], gold)
            oldrank = ranks_of(baseline, gold)
            active, guarded = (v72[f"{view}_v72_{name}"] for name in ("three_active", "one_guarded"))
            text = v73[f"{view}_v73_shared_passage_control"]
            slate = v72[f"{view}_pool"]
            possible = (slate == gold[:, None]).any(1)
            for policy, prediction in zip(POLICIES, (guarded, active, combine(baseline, (active, text))), strict=True):
                rank = ranks_of(prediction, gold)
                key = "v79_"+policy
                row = describe(key, rank, 10, oldrank, view, "validation", COMMAND, candidate_hit=possible)
                row.update(baseline_version="v68", candidate_union_oracle=float(possible.mean()),
                           folds=[changes(rank[h], oldrank[h])["delta_hits"] for _, h in folds],
                           swaps=int((prediction != baseline).sum()),
                           delta_hits_vs_v75=changes(rank, diagnostic)["delta_hits"])
                logs.append(row)
                comparisons.append((key, view, qids, oldrank, rank))
                saved[f"{view}_{key}"] = prediction
                print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"],
                      "folds", row["folds"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **saved)
    append_errors(comparisons)
    update_experiments(logs)


def official_inputs(require_all=True):
    with np.load(V04 / "test_features.npz") as v04, np.load(TEST_MEMORY / "test_review_evidence.npz") as memory:
        ids, qids = v04["item_ids"], v04["query_ids"]
        items, known, pool, ends = (memory[k] for k in ("items", "known", "pool", "ends"))
        if not np.array_equal(memory["qids"], qids) or not np.array_equal(v04["items"], items.ravel()):
            raise ValueError("Official reference memory uses a different production shortlist")
        base = read_anchors(CHAMPION, qids, ids)
        raw_memory = memory["memory"] if require_all else None
    return ids, qids, items, known, pool, ends, base, raw_memory


def prepare_phrases():
    ids, qids, items, known, refs, ends, *_ = official_inputs(require_all=False)
    phrase_inputs(qids, ids, items, known, refs, ends, output=OUT)


def prepare_model():
    from lightgbm import Booster

    path = OUT / "posterior.txt"
    if path.exists():
        return Booster(model_file=str(path))
    gold, qids, data = benchmark()
    cases = validation_cases(gold, qids, data)
    model = train(cases, gold, np.arange(len(gold)), np.empty(0, dtype=gold.dtype))
    model.save_model(str(path))
    print("Fitted the v72 posterior for official test scoring", flush=True)
    return model


def production_posterior():
    ids, qids, items, known, refs, ends, anchor, memory = official_inputs()
    dest = OUT / "test_posterior.npz"
    verify_submission_hashes(CHAMPION)
    if dest.exists():
        with np.load(dest) as cache:
            if not all(np.array_equal(cache[k], v) for k, v in (("qids", qids), ("anchor", anchor), ("known", known))):
                raise ValueError("Cached test posterior uses a different champion or split")
            return ids, qids, anchor, cache["pool"], cache["probabilities"]

    with np.load(TEST_FEATURES / "ranker_features.npz") as z:
        if not np.array_equal(z["qids"], qids) or not np.array_equal(z["original"], items):
            raise ValueError("Test lexical features use a different production split")
        retained = z["pool"]
    dense = np.load(TEST_FEATURES / "ranker_features.npy", mmap_mode="r")
    if dense.shape != (*retained.shape, 45):
        raise ValueError("Test lexical tensor has a different feature schema")
    with np.load("outputs/v59_counterfactual_swap/test_cross.npz") as v59, \
         np.load("outputs/v30_evidence_cross_encoder/test_scores.npz") as v30:
        if not all(np.array_equal(z["qids"], qids) and np.array_equal(z["items"], items) for z in (v59, v30)):
            raise ValueError("Frozen test cross archives use a different query order")
        cross = np.where(v59["mask"], v59["scores"], np.where(v30["selected"], v30["scores"], -np.inf))
    model = prepare_model()
    p_items, p_ends, p_features = phrase_inputs(qids, ids, items, known, refs, ends, output=OUT)
    shards = []
    for lo in range(0, len(qids), 384):
        hi = min(lo+384, len(qids))
        ref_range = slice(ends[lo], ends[hi])
        phrase_range = slice(p_ends[lo], p_ends[hi])
        raw_ref = (refs[ref_range], ends[lo:hi+1]-ends[lo], memory[ref_range])
        phrase = {"test_pool": p_items[phrase_range], "test_ends": p_ends[lo:hi+1]-p_ends[lo],
                  "test_x": p_features[phrase_range]}
        pool, x = assemble("test", anchor[lo:hi], items[lo:hi], retained[lo:hi], dense[lo:hi], known,
                           phrase, cross[lo:hi], memory_data=raw_ref)
        if np.isnan(x[..., 28:45][np.isfinite(x[..., 0])]).any():
            raise ValueError("A retained-catalog candidate lacks required attribute scores")
        p = model.predict(x.reshape(-1, x.shape[-1]), num_threads=6).reshape(pool.shape)
        shards.append((pool, np.where(pool >= 0, p, 0.).astype(np.float32)))
    width = max(pool.shape[1] for pool, _ in shards)
    candidates = np.concatenate([np.pad(pool, ((0, 0), (0, width-pool.shape[1])), constant_values=-1) for pool, _ in shards])
    posterior = np.concatenate([np.pad(p, ((0, 0), (0, width-p.shape[1]))) for _, p in shards])
    np.savez_compressed(dest, qids=qids, anchor=anchor, known=known, pool=candidates, probabilities=posterior)
    return ids, qids, anchor, candidates, posterior


def verify_text(ids, qids, anchor, pool, probabilities):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evidence_ablation_gate import score
    from evidence_cross_encoder import CHECKPOINT, OUT as V30, pack_catalog, pack_reviews

    slate, gain = propose(anchor, pool, probabilities)
    path = OUT / "test_text.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["qids"], qids) or not np.array_equal(saved["slate"], slate):
                raise ValueError("Cached verifier results use different official proposals")
            values = saved["values"]
    else:
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("Use the existing local CUDA environment for the shared-passage verifier")
        device = torch.device("cuda")
        catalog, rows = (records(DATA / k) for k in ("catalog.json", "test_queries.json"))
        if not np.array_equal(ids, [r["item_id"] for r in catalog]) or not np.array_equal(qids, [r["query_id"] for r in rows]):
            raise ValueError("Shared passages use a different test order")
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True)
        model.load_state_dict(torch.load(V30 / "minilm.pt", map_location="cpu", weights_only=True)["state"])
        model.to(device).eval()
        title, docs, idf = pack_catalog(tokenizer, catalog)
        active = np.flatnonzero((slate[..., 0] >= 0).any(1))
        reviews = pack_reviews(tokenizer, [rows[q] for q in active])
        print("Confirming", int((slate[..., 0] >= 0).sum()), "official test proposals on local GPU", flush=True)
        values = np.full((*slate.shape[:2], 5), np.nan, np.float32)
        values[active] = score(model, tokenizer, device, title, docs, idf, reviews, slate[active])
        np.savez_compressed(path, qids=qids, slate=slate, values=values)
    return revise(anchor, slate, gain, values, "shared_passage_control")


def export(policy):
    logs = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    selected = [row for row in logs if row["experiment"] == "v79_"+policy]
    if len(selected) != 2 or not all(r["delta_hits"] > 0 for r in selected):
        raise ValueError("The export policy did not improve both paired views against v68")
    start = time.perf_counter()
    ids, qids, anchor, pool, posterior = production_posterior()
    if policy == "cascade":
        result = combine(anchor, (adjust(anchor, pool, posterior, "three_active"), verify_text(ids, qids, anchor, pool, posterior)))
    else:
        result = adjust(anchor, pool, posterior, policy)
    if not np.array_equal(anchor[:, :3], result[:, :3]) or (result != anchor).sum(1).max() > 3:
        raise ValueError("The official test policy changed too many or protected slots")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(submission=SUBMISSION.as_posix(), sha256=digest, rows=len(qids), policy=policy,
                   changed_queries=int((result != anchor).any(1).sum()),
                   changes=int((result != anchor).sum()), seconds=time.perf_counter()-start,
                   kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-phrases", action="store_true")
    modes.add_argument("--prepare-model", action="store_true")
    modes.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare_phrases:
        prepare_phrases()
    elif args.prepare_model:
        prepare_model()
    elif args.export:
        export(args.export)
    else:
        evaluate()
