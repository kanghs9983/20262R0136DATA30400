"""Build the test counterparts of v72's full-catalog lexical and dense features."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import lexical_residual
import sparse_portfolio_retrieval
from lexical_residual import DATA, validation
from main import queries, records, words
from retrieval_audit import FUSION_WEIGHTS, V04, fuse, retain_shortlist
from retrieval_ranker import catalog_attributes, features
from slot_allocation import OUT as MEMORY
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v78_portfolio_test_retrieval")
SOURCES = set(FUSION_WEIGHTS) | {"title", "store", "description", "features", "bm25_review_rrf", "char_review_max", "word_12"}
ATTRIBUTES = None


def initialize_attributes():
    global ATTRIBUTES
    ATTRIBUTES = catalog_attributes(records(DATA / "catalog.json"))


def construct_block(args):
    lo, pool, sources, rows, original, mask = args
    return lo, features(pool, sources, (), rows, original, attributes=ATTRIBUTES, attribute_mask=mask)


def attribute_selection(ids, qids, original, retained):
    from indexed_source_attribution import SUBMISSION as CHAMPION

    chosen = np.zeros(retained.shape, bool)
    chosen[:, :60] = True
    with np.load(MEMORY / "test_review_evidence.npz") as ref, np.load("outputs/v59_counterfactual_swap/test_cross.npz") as v59, \
         np.load("outputs/v30_evidence_cross_encoder/test_scores.npz") as v30:
        if not all(np.array_equal(z["qids"][:len(qids)], qids) and np.array_equal(z["items"][:len(qids)], original)
                   for z in (ref, v59, v30)):
            raise ValueError("Test attribute selection uses another shortlist")
        anchor = read_anchors(CHAMPION, ref["qids"], ids)[:len(qids)]
        ends, items = ref["ends"], ref["pool"]
        proximity = ref["memory"][:, 0]
        cross = np.where(v59["mask"][:len(qids)], v59["scores"][:len(qids)],
                         np.where(v30["selected"][:len(qids)], v30["scores"][:len(qids)], -np.inf))
        for q in range(len(qids)):
            lo, hi = ends[q:q+2]
            dense = items[lo:hi][np.argsort(-proximity[lo:hi], kind="stable")[:18]]
            closest = np.argsort(-cross[q], kind="stable")[:20]
            shortlist = np.r_[anchor[q], original[q, :42], dense, original[q, closest[np.isfinite(cross[q, closest])]]]
            chosen[q] |= np.isin(retained[q], shortlist)
    return chosen


def cache_target(catalog, ids, fit, rows, original, qids, *, build_retrieval=True):
    key = hashlib.sha256(ids.tobytes()).hexdigest()
    lexical_residual.OUT = OUT
    if build_retrieval:
        reviews = [words(review) for row in rows for review in row["reviews"]]
        joined = queries(rows)
        sparse_portfolio_retrieval.lexical(catalog, reviews, joined, qids, key, SOURCES)
        lexical_residual.dense_views(catalog, ids, fit, reviews, joined, qids, key, SOURCES)
    sources = {}
    for name in SOURCES:
        with np.load(OUT / (name+".npz")) as z:
            if z["catalog_key"].item() != key or not np.array_equal(z["qids"], qids):
                raise ValueError(f"Test archive {name} uses a different catalog or query order")
            sources[name] = z["rank"], z["scores"], float(z["seconds"])
    retained = retain_shortlist(original, fuse(sources, "weighted", 30))
    path = OUT / "ranker_features"
    header = path.with_suffix(".npz")
    if header.exists():
        with np.load(header) as z:
            if not all(np.array_equal(z[k], v) for k, v in (("qids", qids), ("original", original), ("pool", retained))):
                raise ValueError("The retained test shortlist differs from its cached features")
        return retained, np.load(path.with_suffix(".npy"), mmap_mode="r")
    # Work in small batches and write to a memory-mapped array instead of holding the full test tensor.
    attribute_mask = attribute_selection(ids, qids, original, retained)
    print("v78 attribute pairs", int(attribute_mask.sum()), "across", len(qids), "queries", flush=True)
    temporary = path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(*retained.shape, 45))

    def tasks():
        for lo in range(0, len(qids), 400):
            hi = min(lo+400, len(qids))
            sliced = {name: (r[lo:hi], s[lo:hi], elapsed) for name, (r, s, elapsed) in sources.items()}
            yield lo, retained[lo:hi], sliced, rows[lo:hi], original[lo:hi], attribute_mask[lo:hi]

    if len(qids) <= 1000:
        initialize_attributes()
        for lo, block in map(construct_block, tasks()):
            out[lo:lo+len(block)] = block
    else:
        with ProcessPoolExecutor(max_workers=4, initializer=initialize_attributes) as workers:
            for lo, block in workers.map(construct_block, tasks()):
                hi = lo+len(block)
                out[lo:hi] = block
                if hi % 4000 == 0 or hi == len(qids):
                    print("v78 lexical features", hi, "/", len(qids), flush=True)
    out.flush()
    del out
    temporary.replace(path.with_suffix(".npy"))
    np.savez_compressed(header, qids=qids, original=original, pool=retained)
    return retained, np.load(path.with_suffix(".npy"), mmap_mode="r")


def main(limit=None, *, verify=False, dense_only=False, character_only=False, features_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    catalog, ids, fit, held, held_qids = validation()
    if verify:
        lexical_residual.OUT = OUT
        selected = held[:64]
        reviews = [words(review) for row in selected for review in row["reviews"]]
        qids = held_qids[:64]
        sparse_portfolio_retrieval.lexical(catalog, reviews, queries(selected), qids, hashlib.sha256(ids.tobytes()).hexdigest(), SOURCES)
        for name in sorted(SOURCES-{k for k in SOURCES if k.startswith("ltr_")}):
            with np.load(OUT / (name+".npz")) as got, np.load(Path("outputs/v31_lexical_residual") / (name+".npz")) as expected:
                if not np.array_equal(qids, expected["qids"][:len(qids)]):
                    raise ValueError("Verification prefix differs from the original retrieval split")
                difference = int((got["rank"] != expected["rank"][:len(qids)]).sum())
                max_error = float(np.max(np.abs(got["scores"]-expected["scores"][:len(qids)])))
                print(name, "rank differences", difference, "max score delta", max_error, flush=True)
                if difference or max_error > 1e-5:
                    raise ValueError(f"Sparse retrieval parity differs for {name}")
        return
    test = records(DATA / "test_queries.json")
    with np.load(V04 / "test_features.npz") as z:
        qids = z["query_ids"]
        if not np.array_equal(ids, z["item_ids"]) or not np.array_equal(qids, [row["query_id"] for row in test]):
            raise ValueError("The test queries or catalog do not match the production cache")
        original = z["items"].reshape(len(qids), -1)
    rows = test[:limit]
    if dense_only:
        lexical_residual.OUT = OUT
        views = [words(review) for row in rows for review in row["reviews"]]
        lexical_residual.dense_views(catalog, ids, fit, views, queries(rows), qids[:limit],
                                     hashlib.sha256(ids.tobytes()).hexdigest(), SOURCES)
        return
    if character_only:
        lexical_residual.OUT = OUT
        views = [words(review) for row in rows for review in row["reviews"]]
        names = {name for name in SOURCES if name.startswith("char_") or name == "word_12"}
        sparse_portfolio_retrieval.lexical(catalog, views, queries(rows), qids[:limit], hashlib.sha256(ids.tobytes()).hexdigest(), names)
        return
    _, feature = cache_target(catalog, ids, fit, rows, original[:limit], qids[:limit], build_retrieval=not features_only)
    summary = dict(queries=len(rows), feature_shape=list(feature.shape), seconds=time.perf_counter()-start)
    (OUT / "build.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_mutually_exclusive_group()
    subs.add_argument("--smoke", action="store_true")
    subs.add_argument("--verify", action="store_true")
    subs.add_argument("--dense-only", action="store_true")
    subs.add_argument("--character-only", action="store_true")
    subs.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        OUT = OUT / "smoke"
    elif args.verify:
        OUT = OUT / "validation_prefix"
    main(32 if args.smoke else None, verify=args.verify, dense_only=args.dense_only,
         character_only=args.character_only, features_only=args.features_only)
