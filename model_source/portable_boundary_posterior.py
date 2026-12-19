"""Train the boundary posterior on features available for official test queries."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from attribute_ranker import pair_features, product_evidence, review_evidence
from boundary_posterior import POLICIES, adjust, align, train
from check_submission import check
from competitive_query_ensemble import scatter
from expanded_candidate_union import append_errors
from indexed_coverage_reranker import MEMORY, feature_set, flat_to_dense
from indexed_phrase_residual import OUT as V32, subpool
from indexed_phrase_slot_ensemble import verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA
from main import submit
from retrieval_audit import V04, changes, describe, ranks_of, update_experiments
from slot_allocation import OUT as TEST_MEMORY
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v74_portable_boundary")
SUBMISSION = Path("submission/v74_portable_boundary/2024320335_final.csv")
COMMAND = "python -B portable_boundary_posterior.py"
TEXT = Path("outputs/v30_evidence_cross_encoder")
VOTE = Path("outputs/v24_vote_age/test_scores.npz")
PAIR = Path("outputs/v23_review_pair_history/test_scores.npz")


def attributes(catalog, rows):
    products = [product_evidence(row) for row in catalog]
    counts = Counter(term for product in products for term in product[0])
    idf = {term: np.log1p((len(products)-df+.5)/(df+.5)) for term, df in counts.items()}
    weights = [sum(idf[term] for term in product[0]) for product in products]
    return products, [review_evidence(row) for row in rows], idf, weights


def features(base, original, raw, pool, ends, mem, known, text, phrase=None, evidence=None):
    if phrase is None:
        refs, rows, cols = flat_to_dense(pool, ends)
        memory = np.full((*refs.shape, 12), np.nan, np.float32)
        memory[rows, cols] = mem[:, :12]
    else:
        refs, memory = feature_set(pool, ends, mem, *phrase)
    slates = []
    for q, anchor in enumerate(base):
        lexical = original[q]
        # Preserve candidates with strong catalog evidence and separate reference nominations.
        ranking = np.argsort(-np.where(refs[q] >= 0, memory[q, :, 0], -np.inf), kind="stable")[:20]
        phrase_rank = np.argsort(-np.nan_to_num(memory[q, :, 12], nan=-np.inf), kind="stable")[:14] if phrase else []
        model = np.argsort(-text[q], kind="stable")[:20]
        proposed = np.r_[anchor, lexical[:55], refs[q, ranking], refs[q, phrase_rank], lexical[model[np.isfinite(text[q, model])]]]
        proposed = proposed[proposed >= 0]
        _, first = np.unique(proposed, return_index=True)
        slates.append(proposed[np.sort(first)])
    items = np.full((len(slates), max(map(len, slates))), -1, np.int32)
    for q, slate in enumerate(slates):
        items[q, :len(slate)] = slate
    original_rank = scatter(items, original, np.broadcast_to(np.arange(1, original.shape[1]+1), original.shape), np.nan)
    text = scatter(items, original, text, -np.inf)
    group = (items >= 0) & known[items.clip(min=0)]
    member = items[..., None] == base[:, None, :]
    position = np.where(member.any(2), member.argmax(2)+1, 11)
    presence = np.broadcast_to(group.sum(1, keepdims=True), items.shape)
    wide = np.where(np.isfinite(text), text, np.nan)
    context = [np.log1p(position), np.log1p(original_rank), group, presence, wide]
    for enabled in (group, (items >= 0) & ~group):
        ceiling = np.where(enabled, text, -np.inf).max(1)
        ceiling[~np.isfinite(ceiling)] = 0.
        context.append(np.where(enabled, wide-ceiling[:, None], np.nan))
    if evidence is None:
        catalog = align(items, original, raw)
    else:
        products, reviews, idf, weights = evidence
        catalog = np.full((*items.shape, 17), np.nan, np.float32)
        for q, row in enumerate(items):
            present = row >= 0
            catalog[q, present] = [pair_features(reviews[q], products[p], idf, weights[p]) for p in row[present]]
    x = np.concatenate((catalog, align(items, refs, memory), np.stack(context, axis=2)),
                       axis=2, dtype=np.float32)
    return items, x


def valid_cases(qids, gold, data, with_phrase, independent):
    cases = {}
    original = data["original"]
    evidence = None
    if independent:
        from lexical_residual import validation

        catalog, _, _, queries, order = validation()
        if not np.array_equal(order, qids):
            raise ValueError("Independent attribute inputs use a different query order")
        evidence = attributes(catalog, queries)
    with np.load(V04 / "valid_features.npz") as v04, np.load(TEXT / "valid_scores.npz") as neural, \
         np.load(V68 / "predictions.npz") as stored:
        if (not np.array_equal(v04["query_ids"], qids) or not np.array_equal(stored["qids"], qids)
                or not np.array_equal(original, neural["items"]) or not np.array_equal(gold, neural["gold"])
                or not np.array_equal(v04["items"], original.ravel())):
            raise ValueError("Portable benchmark uses a different candidate order")
        catalog = v04["X"].reshape(*original.shape, -1)
        cross = np.where(neural["selected"], neural["scores"], -np.inf)
        for view in PARTITIONS:
            base = stored[f"{view}_v68_reference_only_pool"]
            known = data[f"{view}_known"]
            with np.load(MEMORY[view]) as saved:
                pool, ends, mem = (saved[k] for k in ("pool", "ends", "x"))
            phrase = None
            if with_phrase:
                with np.load(V32 / "features.npz") as indexed:
                    if not np.array_equal(indexed["qids"], qids):
                        raise ValueError("Phrase inputs use another split")
                    phrase = tuple(indexed[f"{view}_{k}"] for k in ("pool", "ends", "x"))
            items, raw = features(base, original, catalog, pool, ends, mem, known,
                                  np.where(known[original], -np.inf, cross), phrase, evidence)
            cases[view] = items, raw, base, known
            print("Portable features", view, items.shape, flush=True)
    return cases


def predict(posterior, items, x):
    logits = posterior.predict(x.reshape(-1, x.shape[-1]), num_threads=6).reshape(items.shape)
    return np.where(items >= 0, logits, 0.)


def evaluate(cases, gold, qids, version, command):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    scores = {view: np.zeros(spec[0].shape, np.float32) for view, spec in cases.items()}
    train_seconds = 0.
    for n, (fit, held) in enumerate(folds, 1):
        start = time.perf_counter()
        model = train(cases, gold, fit, held)
        train_seconds += time.perf_counter()-start
        for view, (items, x, *_) in cases.items():
            scores[view][held] = predict(model, items[held], x[held])
        print(version, "product fold", n, "/", len(folds), flush=True)
    logs, comparisons, rankings = [], [], {"qids": qids}
    for name, (pool, _, anchor, known) in cases.items():
        before = ranks_of(anchor, gold)
        coverage = (pool == gold[:, None]).any(1)
        rankings[f"{name}_items"] = pool
        rankings[f"{name}_posterior"] = scores[name]
        for method, (cap, keep, _) in POLICIES.items():
            start = time.perf_counter()
            result = adjust(anchor, pool, scores[name], method)
            if not np.array_equal(result[:, :keep], anchor[:, :keep]) or (result != anchor).sum(1).max() > cap:
                raise ValueError("Portable boundary policy modified a protected position")
            rank = ranks_of(result, gold)
            key = version+"_"+method
            entry = describe(key, rank, 10, before, name, "validation", command, candidate_hit=coverage)
            entry.update(baseline_version="v68", candidate_union_oracle=float(coverage.mean()),
                         train_seconds=train_seconds, inference_seconds=time.perf_counter()-start,
                         swaps=int((result != anchor).sum()),
                         folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                         indexed_delta_hits=changes(rank[known[gold]], before[known[gold]])["delta_hits"],
                         unindexed_delta_hits=changes(rank[~known[gold]], before[~known[gold]])["delta_hits"])
            logs.append(entry)
            comparisons.append((key, name, qids, before, rank))
            rankings[f"{name}_{key}"] = result
            print(name, method, f"{entry['r10']:.5f}", "new/lost", entry["new_hits"], entry["lost_hits"],
                  "folds", entry["folds"], flush=True)
    np.savez_compressed(OUT / "predictions.npz", **rankings)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    append_errors(comparisons)
    update_experiments(logs)


def export(method, cases, gold, version, with_phrase, independent):
    logs = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    rows = [row for row in logs if row["experiment"] == version+"_"+method]
    if len(rows) != 2 or not all(row["delta_hits"] > 0 for row in rows):
        raise ValueError("Export requires positive paired validation gains")
    verify_submission_hashes(CHAMPION)
    start = time.perf_counter()
    model = train(cases, gold, np.arange(len(gold)), np.empty(0, dtype=gold.dtype))
    model.save_model(str(OUT / "posterior.txt"))
    with np.load(V04 / "test_features.npz") as archive, np.load(TEXT / "test_scores.npz") as neural, \
         np.load(TEST_MEMORY / "test_review_evidence.npz") as refs:
        qids, ids = archive["query_ids"], archive["item_ids"]
        items, known, pool, ends, memory = (refs[k] for k in ("items", "known", "pool", "ends", "memory"))
        if (not np.array_equal(items.ravel(), archive["items"]) or not np.array_equal(items, neural["items"])
                or not all(np.array_equal(s["qids"], qids) for s in (neural, refs))):
            raise ValueError("Official test caches disagree on candidate or query order")
        raw = archive["X"].reshape(*items.shape, -1)
        cross = np.where(neural["selected"] & ~known[items], neural["scores"], -np.inf)
    original = read_anchors(CHAMPION, qids, ids)
    phrase = phrase_inputs(qids, ids, items, known, pool, ends) if with_phrase else None
    evidence = None
    if independent:
        from main import records

        catalog, queries = (records(DATA / name) for name in ("catalog.json", "test_queries.json"))
        if not np.array_equal([r["query_id"] for r in queries], qids) or not np.array_equal([p["item_id"] for p in catalog], ids):
            raise ValueError("Independent test attributes use a different order")
        evidence = attributes(catalog, queries)
    updated = original.copy()
    for lo in range(0, len(qids), 600):
        hi = min(lo+600, len(qids))
        section = slice(ends[lo], ends[hi])
        p = None
        if phrase is not None:
            pool_ph, ends_ph, x_ph = phrase
            section_ph = slice(ends_ph[lo], ends_ph[hi])
            p = (pool_ph[section_ph], ends_ph[lo:hi+1]-ends_ph[lo], x_ph[section_ph])
        attrs = None if evidence is None else (evidence[0], evidence[1][lo:hi], *evidence[2:])
        candidates, x = features(original[lo:hi], items[lo:hi], raw[lo:hi], pool[section],
                                 ends[lo:hi+1]-ends[lo], memory[section], known, cross[lo:hi], p, attrs)
        updated[lo:hi] = adjust(original[lo:hi], candidates, predict(model, candidates, x), method)
    cap, protected, _ = POLICIES[method]
    if not np.array_equal(original[:, :protected], updated[:, :protected]) or (original != updated).sum(1).max() > cap:
        raise ValueError("Official test boundary policy modified a protected slot")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[updated])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest, policy=method,
                  changed_queries=int((updated != original).any(1).sum()), seconds=time.perf_counter()-start,
                  kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


def phrase_inputs(qids, ids, items, known, pool, ends, *, output=None):
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

    from indexed_phrase_residual import phrase_pairs
    from indexed_phrase_submission import V30
    from lexical_residual import TOKEN
    from main import records, words

    with np.load(VOTE) as vote, np.load(PAIR) as pair:
        if any(not np.array_equal(z[k], v) for z in (vote, pair) for k, v in
               (("items", items), ("qids", qids), ("known", known), ("pool", pool), ("ends", ends))):
            raise ValueError("Test phrase and raw reference pools differ")
        pick, limits = subpool(pool, ends, vote["scores"], pair["paired"], read_anchors(V30, qids, ids))
    target = pool[pick]
    cache = (OUT if output is None else output) / "phrase_features.npz"
    if cache.exists():
        with np.load(cache) as z:
            if not all(np.array_equal(z[k], v) for k, v in (("qids", qids), ("pool", target), ("ends", limits))):
                raise ValueError("Saved portable phrase features use other candidates")
            return target, limits, z["x"]
    train_rows, test_rows = (records(DATA / name) for name in ("train_gold.json", "test_queries.json"))
    if not np.array_equal([r["query_id"] for r in test_rows], qids):
        raise ValueError("Official queries are out of order")
    catalog = {product: i for i, product in enumerate(ids)}
    reference = np.full(len(ids), -1, np.int32)
    reference[[catalog[r["item_id"]] for r in train_rows]] = np.arange(len(train_rows))
    if (reference[target] < 0).any():
        raise ValueError("A selected candidate has no reference reviews")
    train_review = [v for row in train_rows for v in row["reviews"]]
    test_review = [v for row in test_rows for v in row["reviews"]]
    vec = HashingVectorizer(ngram_range=(2, 3), token_pattern=TOKEN, n_features=2**20,
                            alternate_sign=False, norm=None, dtype=np.float32)
    counts = vec.transform(words(r) for r in train_review)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
    matrix = vstack((tfidf.transform(counts, copy=False), tfidf.transform(vec.transform(words(r) for r in test_review))),
                    format="csr")
    review = train_review+test_review
    dates = np.fromiter((r["timestamp"]/86400000 for r in review), dtype=np.float32)
    rating = np.fromiter((r["rating"] for r in review), dtype=np.float32)
    query = np.repeat(np.arange(len(qids)), np.diff(limits))+len(train_rows)
    x = np.zeros((len(target), 15), np.float32)
    for offset in range(5):
        q_view = (offset+np.arange(2)) % 5
        r_view = np.setdiff1d(np.arange(5), q_view)
        x += phrase_pairs(matrix, dates, rating, query, reference[target], q_view, r_view)/5
        print("v76 raw phrase features", offset+1, "/ 5", len(target), "pairs", flush=True)
    np.savez_compressed(cache, qids=qids, pool=target, ends=limits, x=x)
    return target, limits, x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=tuple(POLICIES))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--phrase", action="store_true")
    inputs.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    version = "v77" if args.independent else "v76" if args.phrase else "v74"
    if args.independent:
        OUT = Path("outputs/v77_independent_boundary")
        SUBMISSION = Path("submission/v77_independent_boundary/2024320335_final.csv")
    elif args.phrase:
        OUT = Path("outputs/v76_phrase_boundary")
        SUBMISSION = Path("submission/v76_phrase_boundary/2024320335_final.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    gold, qids, data = benchmark()
    add_phrase = args.phrase or args.independent
    cases = valid_cases(qids, gold, data, add_phrase, args.independent)
    if args.export:
        export(args.export, cases, gold, version, add_phrase, args.independent)
    else:
        mode = " --independent" if args.independent else " --phrase" if args.phrase else ""
        evaluate(cases, gold, qids, version, COMMAND+mode)
