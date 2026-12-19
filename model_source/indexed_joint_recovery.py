"""Export the indexed joint/phrase policy with product-grouped validation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from lightgbm import Booster
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.model_selection import GroupKFold

from check_submission import check
from competitive_query_ensemble import normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from indexed_phrase_residual import OUT as V32, VIEWS, phrase_pairs, subpool
from indexed_phrase_slot_ensemble import ANCHOR, PARENT, V22, V30, V56, verify, verify_submission_hashes
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA, TOKEN
from main import records, submit, words
from retrieval_audit import V04, changes, describe, ranks_of, update_experiments
from review_metadata_ranker import metadata, metadata_features
from robust_slot_ensemble import choose as compare_slots
from slot_allocation import OUT as MEMORY
from slot_rebalance import OUT as V29, evidence, fit_joint, join_features, reference_block, scores, validation_data
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v69_indexed_joint_recovery")
SUBMISSION = Path("submission/v69_indexed_joint_recovery/2024320335_final.csv")
COMMAND = "python -B indexed_joint_recovery.py"
NAME = "v69_indexed_joint_recovery"
TEXT_NAME = "v70_joint_catalog_evidence"


def metadata_scores(early, joint):
    early = normalize(early)
    return early, .78*early+.22*normalize(joint)


def shortlist(anchor, parent, original, known, meta):
    member = original[..., None] == anchor[:, None, :]
    indexed = known[original]
    incoming = ~member.any(2) & indexed & (meta >= .012)
    outgoing = member[..., 5:].any(2) & indexed & (meta > 0) & (meta <= .055)
    return np.flatnonzero((anchor == parent).all(1) & incoming.any(1) & outgoing.any(1))


def align_phrase(original, known, early, cold, pool, ends, values):
    width = int(np.diff(ends).max())
    ids = np.full((len(original), width), -1, np.int32)
    phrase = np.zeros(ids.shape)
    rows = np.repeat(np.arange(len(original)), np.diff(ends))
    cols = np.arange(len(pool))-ends[rows]
    ids[rows, cols] = pool
    phrase[rows, cols] = values
    mass = (early*known[original]).sum(1, keepdims=True)
    group_mass = np.divide(mass, mass + (1-mass)*cold[:, None], out=np.zeros_like(mass),
                           where=mass > 0)
    return scatter(original, ids, normalize(phrase)*group_mass)


def choose(anchor, original, known, meta, phrase):
    result = anchor.copy()
    for q, row in enumerate(original):
        current = row[:, None] == anchor[q]
        lower = np.minimum(meta[q], phrase[q])
        risk = np.maximum(meta[q], phrase[q])
        incoming = np.flatnonzero(known[row] & ~current.any(1) & (lower >= .012))
        outgoing = np.flatnonzero(known[row] & current[:, 5:].any(1) & (lower > 0) & (risk <= .055))
        if not len(incoming) or not len(outgoing):
            continue
        add, drop = incoming[lower[incoming].argmax()], outgoing[risk[outgoing].argmin()]
        if lower[add]-risk[drop] >= .006:
            result[q, current[drop].argmax()] = row[add]
    return result


def arbitrate(anchor, parent, original, known, early, meta, phrase, cross):
    warm_mass = (early*known[original]).sum(1, keepdims=True)
    cold = ranked_probability(np.where(known[original], -np.inf, cross), .85)*(1-warm_mass)
    zeros = np.zeros(meta.shape)
    experts = np.stack((meta, meta, phrase+cold, zeros, zeros), axis=2)
    proposed = compare_slots(anchor, parent, known, original, experts, .006)
    q, slot = np.nonzero(proposed != anchor)
    keep = known[proposed[q, slot]]
    result = anchor.copy()
    result[q[keep], slot[keep]] = proposed[q[keep], slot[keep]]
    return result


def text_scores(tag, qids, original, known, anchor, meta, phrase, catalog, reviews):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evidence_cross_encoder import CHECKPOINT, OUT as V30_MODEL, pack_catalog, pack_reviews, score_pairs

    member = original[..., None] == anchor[:, None, :]
    selected = known[original] & (member[..., 5:].any(2) | (~member.any(2) & (meta >= .012) & (phrase > 0)))
    path = OUT / f"text_{tag}.npz"
    if path.exists():
        with np.load(path) as cached:
            if not all(np.array_equal(cached[k], v) for k, v in
                       (("qids", qids), ("items", original), ("selected", selected))):
                raise ValueError("Cached catalog evidence uses a different candidate mask")
            return cached["scores"]
    if not torch.cuda.is_available():
        raise RuntimeError("Run the catalog evidence scorer in the existing local CUDA environment")
    device = torch.device("cuda")
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, local_files_only=True, use_safetensors=True)
    checkpoint = torch.load(V30_MODEL / "minilm.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model.to(device)
    title, docs, idf = pack_catalog(tokenizer, catalog)
    review = pack_reviews(tokenizer, reviews)
    print("v70", tag, "matching", int(selected.sum()), "review-product pairs on local GPU", flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    values = np.where(selected, score_pairs(model, tokenizer, review, title, docs, idf, original, selected, device), -np.inf)
    np.savez_compressed(path, qids=qids, items=original, selected=selected, scores=values,
                        seconds=time.perf_counter()-started, gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    return values


def with_catalog(anchor, parent, original, known, early, meta, phrase, cold, warm):
    warm_mass = (early*known[original]).sum(1, keepdims=True)
    scores = np.where(known[original], warm, cold)
    catalog_probability = ranked_probability(scores, .85)
    specialized = phrase+catalog_probability*(1-warm_mass)
    experts = np.stack((meta, meta, specialized, np.zeros(meta.shape), np.zeros(meta.shape)), axis=2)
    trial = compare_slots(anchor, parent, known, original, experts, .006)
    q, slot = np.nonzero(trial != anchor)
    keep = known[trial[q, slot]]
    result = anchor.copy()
    result[q[keep], slot[keep]] = trial[q[keep], slot[keep]]
    return result


def evaluate(text=False):
    start = time.perf_counter()
    gold, qids, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    original = data["original"]
    logs, pairs, predictions = [], [], {"qids": qids}
    if text:
        from lexical_residual import validation

        catalog, _, _, queries, ordered = validation()
        if not np.array_equal(qids, ordered):
            raise ValueError("Catalog evidence uses a different validation order")
    with np.load(V56 / "predictions.npz") as old, np.load(V22 / "oof_scores.npz") as prior, \
         np.load(V29 / "oof_scores.npz") as joint, np.load(V32 / "features.npz") as refs, \
         np.load(V32 / "oof_scores.npz") as phrase, np.load("outputs/v30_evidence_cross_encoder/valid_scores.npz") as cross:
        if (not all(np.array_equal(a["qids"], qids) for a in (old, refs, phrase))
                or not all(np.array_equal(a["items"], original) and np.array_equal(a["gold"], gold)
                           for a in (prior, joint, cross))):
            raise ValueError("Validation candidate archives do not align")
        selected, cross_scores = cross["selected"], cross["scores"]
        cross_scores = np.where(selected, cross_scores, -np.inf)
        for view in PARTITIONS:
            anchor = old[f"{view}_v56_strong_view"]
            parent, known = (data[f"{view}_{k}"] for k in ("anchor", "known"))
            early, combined = metadata_scores(prior[f"{view}_joint"], joint[view])
            rows = shortlist(anchor, parent, original, known, combined)
            pool, ends = (refs[f"{view}_{k}"] for k in ("pool", "ends"))
            cold = (selected & ~known[original]).any(1)
            aligned = align_phrase(original, known, early, cold, pool, ends, phrase[view])
            existing = ranks_of(anchor, gold)
            coverage = (existing <= 10) | ((original == gold[:, None]) & (aligned > 0)).any(1)
            for method in (("text",) if text else ("warm", "arbitrated")):
                result = anchor.copy()
                if method == "warm":
                    result[rows] = choose(anchor[rows], original[rows], known, combined[rows], aligned[rows])
                elif method == "arbitrated":
                    result[rows] = arbitrate(anchor[rows], parent[rows], original[rows], known, early[rows], combined[rows],
                                             aligned[rows], cross_scores[rows])
                else:
                    warm = text_scores(view, qids[rows], original[rows], known, anchor[rows], combined[rows],
                                       aligned[rows], catalog, [queries[i] for i in rows])
                    result[rows] = with_catalog(anchor[rows], parent[rows], original[rows], known,
                                                early[rows], combined[rows], aligned[rows], cross_scores[rows], warm)
                verify(result, anchor, known)
                key = TEXT_NAME if text else NAME if method == "warm" else NAME+"_arbitrated"
                rank = ranks_of(result, gold)
                entry = describe(key, rank, 10, existing, view, "validation", COMMAND, candidate_hit=coverage)
                entry.update(baseline_version="v56", candidate_union_oracle=float(coverage.mean()),
                             swaps=int((result != anchor).any(1).sum()), inference_seconds=time.perf_counter()-start,
                             folds=[changes(rank[h], existing[h])["delta_hits"] for _, h in folds])
                if text:
                    with np.load(OUT / f"text_{view}.npz") as timing:
                        entry.update(gpu_peak_allocated_mib=float(timing["gpu_mib"]),
                                     inference_seconds=float(timing["seconds"]), reproduce=COMMAND+" --warm-text")
                logs.append(entry)
                pairs.append((key, view, qids, existing, rank))
                predictions[f"{view}_{method}"] = result
                print(view, method, f"{entry['r10']:.5f}", "new/lost", entry["new_hits"], entry["lost_hits"],
                      "folds", entry["folds"], "swaps", entry["swaps"], flush=True)
    prefix = "text_" if text else ""
    (OUT / f"{prefix}metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / f"{prefix}predictions.npz", **predictions)
    append_errors(pairs)
    update_experiments(logs)


def joint_test(original, qids, known, ids, train, test, rows, *, output=OUT):
    path = output / "joint_test.npz"
    if path.exists():
        with np.load(path) as cached:
            if not np.array_equal(cached["qids"], qids[rows]) or not np.array_equal(cached["items"], original[rows]):
                raise ValueError("Joint test score cache has a different shortlist")
            return cached["scores"]
    started = time.perf_counter()
    model_file = OUT / "joint_model.txt"
    if model_file.exists():
        model = Booster(model_file=str(model_file))
    else:
        items, gold, raw, cases, features = validation_data()
        model = fit_joint(list(features.values()), items, gold, [cases[v][0] for v in features], raw).booster_
        model.save_model(str(model_file))
        del raw, features
        print("v69 fitted joint scorer", round(time.perf_counter()-started), "s", flush=True)
    with np.load(MEMORY / "test_review_evidence.npz") as saved:
        if not all(np.array_equal(saved[k], v) for k, v in (("items", original), ("qids", qids), ("known", known))):
            raise ValueError("Test memory uses another candidate order")
        pool, ends, memory = (saved[k] for k in ("pool", "ends", "memory"))
    orig, rival, extra = evidence("test", original, qids)
    selected = np.flatnonzero(known)
    lookup = {item: i for i, item in enumerate(ids)}
    mapped = np.array([lookup[r["item_id"]] for r in train])
    if not np.array_equal(np.sort(mapped), selected):
        raise ValueError("Indexed reference metadata differs from official test coverage")
    ref = metadata(train)[mapped.argsort()]
    query = metadata([test[i] for i in rows])
    sizes = ends[rows+1]-ends[rows]
    offsets = np.r_[0, sizes.cumsum()]
    indices = np.repeat(ends[rows], sizes)+np.arange(offsets[-1])-np.repeat(offsets[:-1], sizes)
    p, m = pool[indices], memory[indices]
    values = np.zeros_like(original[rows], dtype=np.float32)
    for query_view, ref_view in VIEWS.values():
        for lo in range(0, len(rows), 384):
            hi = min(lo+384, len(rows))
            local = slice(offsets[lo], offsets[hi])
            bounds = offsets[lo:hi+1]-offsets[lo]
            temporal = metadata_features(query[lo:hi, query_view], ref[:, ref_view], selected, p[local], bounds, len(ids))
            chosen = rows[lo:hi]
            items = original[chosen]
            memory_block = reference_block(items, known, p[local], bounds, m[local], temporal)
            raw = np.concatenate((orig[chosen], rival[chosen], *(x[chosen] for x in extra)), axis=2, dtype=np.float32)
            matrix = join_features(items, known, raw, memory_block)
            values[lo:hi] += model.predict(matrix.reshape(-1, matrix.shape[-1]), num_threads=6).reshape(items.shape)/len(VIEWS)
    np.savez_compressed(path, qids=qids[rows], items=original[rows], scores=values)
    print("v69 joint test queries", len(rows), "seconds", round(time.perf_counter()-started), flush=True)
    return values


def phrase_test(qids, ids, train, test, rows, pool, ends, *, output=OUT):
    path = output / "phrase_test.npz"
    if path.exists():
        with np.load(path) as cached:
            if not all(np.array_equal(cached[k], v) for k, v in (("qids", qids[rows]), ("pool", pool), ("ends", ends))):
                raise ValueError("Test phrase cache has a different candidate order")
            return cached["scores"]
    lookup = {item: i for i, item in enumerate(ids)}
    refs = np.full(len(ids), -1, np.int32)
    refs[[lookup[r["item_id"]] for r in train]] = np.arange(len(train))
    if (refs[pool] < 0).any():
        raise ValueError("A phrase candidate is absent from supplied reference reviews")
    corpus = [v for row in train for v in row["reviews"]]
    queries = [v for i in rows for v in test[i]["reviews"]]
    vectorizer = HashingVectorizer(ngram_range=(2, 3), token_pattern=TOKEN, n_features=2**20,
                                   alternate_sign=False, norm=None, dtype=np.float32)
    counts = vectorizer.transform(words(v) for v in corpus)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
    matrix = vstack((tfidf.transform(counts, copy=False),
                     tfidf.transform(vectorizer.transform(words(v) for v in queries))), format="csr")
    days = np.fromiter((v["timestamp"]/86400000. for v in corpus+queries), dtype=np.float32)
    rating = np.fromiter((v["rating"] for v in corpus+queries), dtype=np.float32)
    q = np.repeat(np.arange(len(rows)), np.diff(ends))+len(train)
    model = Booster(model_file=str(V32 / "full_model.txt"))
    values = np.zeros(len(pool), np.float32)
    for i in range(5):
        q_view = np.array([i, (i+1)%5])
        r_view = np.setdiff1d(np.arange(5), q_view)
        x = phrase_pairs(matrix, days, rating, q, refs[pool], q_view, r_view)
        values += model.predict(x, num_threads=6)/5
        print("v69 full phrase view", i+1, "/ 5", len(pool), "pairs", flush=True)
    np.savez_compressed(path, qids=qids[rows], pool=pool, ends=ends, scores=values)
    return values


def export(method):
    prefix = "text_" if method == "text" else ""
    metrics = json.loads((OUT / f"{prefix}metrics.json").read_text(encoding="utf-8"))
    key = TEXT_NAME if method == "text" else NAME if method == "warm" else NAME+"_arbitrated"
    accepted = [row for row in metrics if row["experiment"] == key]
    if len(accepted) != 2 or not all(row["delta_hits"] > 0 for row in accepted):
        raise ValueError("Export requires a gain on both validation views")
    verify_submission_hashes(ANCHOR, PARENT)
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    with np.load(V22 / "test_joint_scores.npz") as prior, np.load("outputs/v24_vote_age/test_scores.npz") as vote, \
         np.load("outputs/v23_review_pair_history/test_scores.npz") as pair, \
         np.load("outputs/v30_evidence_cross_encoder/test_scores.npz") as cross:
        qids, original, known, raw = (prior[k] for k in ("qids", "items", "known", "scores"))
        if (not all(np.array_equal(c["qids"], qids) and np.array_equal(c["items"], original) for c in (vote, pair, cross))
                or not all(np.array_equal(vote[k], pair[k]) for k in ("pool", "ends", "known"))
                or not np.array_equal(known, vote["known"])):
            raise ValueError("Test archives disagree on their source candidates")
        selected = cross["selected"]
        cold = (selected & ~known[original]).any(1)
        cross_scores = np.where(selected, cross["scores"], -np.inf)
        pool, ends, base = (vote[k] for k in ("pool", "ends", "scores"))
        paired = pair["paired"]
    train, test = (records(DATA / path) for path in ("train_gold.json", "test_queries.json"))
    if not np.array_equal([r["query_id"] for r in test], qids):
        raise ValueError("Official test query order changed")
    anchor, parent, earlier = (read_anchors(path, qids, ids) for path in (ANCHOR, PARENT, V30))
    # A joint-score fit needs only rows with both a replaceable and a new indexed product.
    member = original[..., None] == anchor[:, None, :]
    indexed = known[original]
    possible = (indexed & member[..., 5:].any(2)).any(1) & (indexed & ~member.any(2)).any(1)
    rows = np.flatnonzero((anchor == parent).all(1) & possible)
    joint = joint_test(original, qids, known, ids, train, test, rows)
    early, meta = metadata_scores(raw[rows], joint)
    eligible = shortlist(anchor[rows], parent[rows], original[rows], known, meta)
    rows, early, meta = rows[eligible], early[eligible], meta[eligible]
    sizes = ends[rows+1]-ends[rows]
    local = np.r_[0, sizes.cumsum()]
    use = np.repeat(ends[rows], sizes)+np.arange(local[-1])-np.repeat(local[:-1], sizes)
    selected, local = subpool(pool[use], local, base[use], paired[use], earlier[rows])
    pool = pool[use[selected]]
    phrase = phrase_test(qids, ids, train, test, rows, pool, local)
    p = align_phrase(original[rows], known, early, cold[rows], pool, local, phrase)
    result = anchor.copy()
    if method == "warm":
        result[rows] = choose(anchor[rows], original[rows], known, meta, p)
    elif method == "arbitrated":
        result[rows] = arbitrate(anchor[rows], parent[rows], original[rows], known, early, meta, p, cross_scores[rows])
    else:
        catalog = records(DATA / "catalog.json")
        if not np.array_equal([item["item_id"] for item in catalog], ids):
            raise ValueError("The catalog evidence uses a different product order")
        warm = text_scores("test", qids[rows], original[rows], known, anchor[rows], meta, p,
                           catalog, [test[i] for i in rows])
        result[rows] = with_catalog(anchor[rows], parent[rows], original[rows], known,
                                    early, meta, p, cross_scores[rows], warm)
    verify(result, anchor, known)
    submission = Path("submission/v70_joint_catalog_evidence/2024320335_final.csv") if method == "text" else SUBMISSION
    submission.parent.mkdir(parents=True, exist_ok=True)
    submit(None, submission, qids, ids[result])
    check(submission, DATA)
    with submission.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(submission=submission.as_posix(), rows=len(qids), sha256=digest, policy=method,
                  changed_vs_v56=int((result != anchor).any(1).sum()), kaggle_public_recall_at_10=None)
    (OUT / f"{prefix}submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", choices=("warm", "arbitrated", "text"))
    mode.add_argument("--warm-text", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    export(args.export) if args.export else evaluate(args.warm_text)
