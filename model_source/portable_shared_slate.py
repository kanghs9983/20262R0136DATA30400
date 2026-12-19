"""Export the matched-test version of the shared-passage recovery policy."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from lightgbm import Booster

from check_submission import check
from competitive_query_ensemble import scatter
from evidence_cross_encoder import pack_catalog, pack_reviews
from independent_reference_cascade import OUT as V82, SUBMISSION as BASE, export as export_base
from indexed_coverage_reranker import MEMORY, feature_set, fit_rankers, predict
from indexed_phrase_residual import OUT as V32
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import records, submit
from portable_boundary_posterior import phrase_inputs
from portable_recovery_cascade import OUT as V79, official_inputs, production_posterior
from shared_slate_recovery import model_and_tokenizer, needed_scores, nominate, revise, score
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v83_portable_shared_slate")
SUBMISSION = Path("submission/v83_portable_shared_slate/2024320335_final.csv")


def candidate_models():
    paths = [OUT / (name+".txt") for name in ("indexed_binary", "indexed_ranker")]
    if all(path.exists() for path in paths):
        return tuple(Booster(model_file=str(path)) for path in paths)
    gold, ids, _ = benchmark()
    data = []
    with np.load(V32 / "features.npz") as phrase:
        if not np.array_equal(phrase["qids"], ids):
            raise ValueError("The indexed head uses a different validation split")
        for view in PARTITIONS:
            with np.load(MEMORY[view]) as saved:
                pool, ends, mem = (saved[k] for k in ("pool", "ends", "x"))
            data.append(feature_set(pool, ends, mem, *(phrase[f"{view}_{k}"] for k in ("pool", "ends", "x"))))
    width = max(pool.shape[1] for pool, _ in data)
    items = np.concatenate([np.pad(pool, ((0, 0), (0, width-pool.shape[1])), constant_values=-1) for pool, _ in data])
    matrix = np.concatenate([np.pad(x, ((0, 0), (0, width-x.shape[1]), (0, 0)), constant_values=np.nan) for _, x in data])
    target = np.tile(gold, len(data))
    models = fit_rankers(items, matrix, target, np.arange(len(target)), np.empty(0, dtype=gold.dtype))
    for model, path in zip(models, paths, strict=True):
        model.save_model(str(path))
    print("Fitted the two indexed recommendation heads for official test scoring", flush=True)
    return models


def indexed_test():
    ids, qids, original, known, pool, ends, _, memory = official_inputs()
    path = OUT / "test_indexed.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(saved["qids"], qids):
                raise ValueError("Cached indexed recommendations use a different query order")
            return qids, saved["items"], saved["scores"]
    phrase_pool, phrase_ends, phrase = phrase_inputs(qids, ids, original, known, pool, ends, output=V79)
    models = candidate_models()
    chunks = []
    for lo in range(0, len(qids), 384):
        hi = min(lo+384, len(qids))
        ref_span = slice(ends[lo], ends[hi])
        phrase_span = slice(phrase_ends[lo], phrase_ends[hi])
        items, x = feature_set(pool[ref_span], ends[lo:hi+1]-ends[lo], memory[ref_span],
                               phrase_pool[phrase_span], phrase_ends[lo:hi+1]-phrase_ends[lo], phrase[phrase_span])
        a, b = predict(models, x, items)
        chunks.append((items, ((a+b)*.5).astype(np.float32)))
    width = max(items.shape[1] for items, _ in chunks)
    refs = np.concatenate([np.pad(items, ((0, 0), (0, width-items.shape[1])), constant_values=-1) for items, _ in chunks])
    learned = np.concatenate([np.pad(p, ((0, 0), (0, width-p.shape[1]))) for _, p in chunks])
    np.savez_compressed(path, qids=qids, items=refs, scores=learned)
    print("Official indexed nominee scores", len(qids), "queries", flush=True)
    return qids, refs, learned


def base_for_export(qids, ids):
    if not BASE.exists():
        export_base()
    manifest = json.loads((V82 / "submission_check.json").read_text(encoding="utf-8"))
    with BASE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("The v82 official base differs from its validated checksum")
    return read_anchors(BASE, qids, ids)


def export():
    rows = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    chosen = [r for r in rows if r["experiment"] == "v83_both_passages"]
    if len(chosen) != 2 or not all(r["delta_hits"] > 0 for r in chosen):
        raise ValueError("The shared passages must improve both matched validation views")
    t = time.perf_counter()
    ids, qids, parent, pool, posterior = production_posterior()
    base = base_for_export(qids, ids)
    qids_index, refs, learned = indexed_test()
    if not np.array_equal(qids_index, qids):
        raise ValueError("Indexed candidates differ from the test posterior order")
    slate = nominate(base, parent, pool, posterior, refs, learned)
    probabilities = scatter(slate, pool, posterior)
    needed = needed_scores(base, parent, slate, probabilities)
    cache = OUT / "test_passages.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if not all(np.array_equal(saved[k], v) for k, v in (("qids", qids), ("slate", slate), ("needed", needed))):
                raise ValueError("Stored shared passages use different official candidates")
            logits = saved["scores"]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Use the existing CUDA environment for the shared test passages")
        torch.set_num_threads(4)
        device = torch.device("cuda")
        catalog, rows = (records(DATA / key) for key in ("catalog.json", "test_queries.json"))
        if not np.array_equal(ids, [r["item_id"] for r in catalog]) or not np.array_equal(qids, [r["query_id"] for r in rows]):
            raise ValueError("Shared test passage inputs do not match the production indexes")
        tokenizer, model = model_and_tokenizer(device)
        title, docs, idf = pack_catalog(tokenizer, catalog)
        marked = np.flatnonzero(needed.any(1))
        review = pack_reviews(tokenizer, [rows[q] for q in marked])
        print("Official shared passage verification", int(needed.sum()), "products on local GPU", flush=True)
        logits = np.full((2, *slate.shape), -np.inf, np.float32)
        logits[:, marked] = score(model, tokenizer, device, review, title, docs, idf, slate[marked], needed[marked])
        np.savez_compressed(cache, qids=qids, slate=slate, needed=needed, scores=logits)
    result = revise(base, parent, slate, probabilities, logits, "both_passages")
    if (not np.array_equal(base[:, :5], result[:, :5]) or not np.array_equal(base[base != parent], result[base != parent])
            or (base != result).sum(1).max() > 1):
        raise ValueError("The official shared-passage pass violated the protected slots")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest,
                  changes_vs_v82=int((result != base).sum()),
                  changed_queries_vs_v68=int((result != parent).any(1).sum()),
                  seconds=time.perf_counter()-t, kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-model", action="store_true")
    parser.add_argument("--prepare-indexed", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare_model:
        candidate_models()
    elif args.prepare_indexed:
        indexed_test()
    else:
        export()
