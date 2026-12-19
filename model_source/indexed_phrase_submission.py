"""Export the locally tested indexed phrase guard as a separate submission."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from check_submission import check
from indexed_phrase_residual import (OUT, VIEWS, choose_swaps, fit_classifier, phrase_pairs, ref_logits,
                                     subpool)
from lexical_residual import DATA, TOKEN
from main import records, submit, words
from retrieval_audit import V04, baseline
from v04_rival_fusion import read_anchors

V30 = Path("submission/v30_candidate_set/2024320335_final.csv")
SUBMISSION = Path("submission/v32_indexed_phrases/2024320335_final.csv")


def required_pairs(anchor, pool, starts, base, paired):
    logits = (ref_logits(base)+ref_logits(paired))/2
    needed = np.zeros(len(pool), dtype=bool)
    for row, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
        inside = np.isin(pool[lo:hi], anchor[row])
        evidence = logits[lo:hi]
        drop = np.flatnonzero(inside & (evidence < ref_logits(np.float32(.20))))
        add = np.flatnonzero(~inside)
        pair = (evidence[add, None]-evidence[drop]) >= .15
        needed[lo+drop[pair.any(0)]] = True
        needed[lo+add[pair.any(1)]] = True
    return needed


def main():
    started = time.perf_counter()
    with np.load(V04 / "valid_features.npz") as data:
        ids = data["item_ids"]
    with np.load("outputs/v24_vote_age/test_scores.npz") as vote, np.load(
            "outputs/v23_review_pair_history/test_scores.npz") as pair:
        for name in ("items", "qids", "pool", "ends", "known"):
            if not np.array_equal(vote[name], pair[name]):
                raise ValueError(f"Reference test caches disagree on {name}")
        qids, known, pool, ends, base = (vote[name] for name in ("qids","known","pool","ends","scores"))
        paired = pair["paired"]
    anchor = read_anchors(V30, qids, ids)
    choice, ends = subpool(pool, ends, base, paired, anchor)
    pool, base, paired = pool[choice], base[choice], paired[choice]
    needed = required_pairs(anchor, pool, ends, base, paired)
    cache = OUT / "test_scores.npz"
    if cache.exists():
        with np.load(cache) as saved:
            expected = {"qids": qids, "pool": pool, "ends": ends, "needed": needed}
            if any(not np.array_equal(saved[key], value) for key, value in expected.items()):
                raise ValueError("Cached phrase scores use another v30 submission or pool")
            probabilities = saved["probabilities"]
    else:
        _, gold, valid_qids, _ = baseline()
        features, labels = [], []
        with np.load(OUT / "features.npz") as learned:
            if not np.array_equal(learned["qids"], valid_qids):
                raise ValueError("Indexed training features use another validation split")
            for name in VIEWS:
                p, e, x = (learned[f"{name}_{key}"] for key in ("pool", "ends", "x"))
                q = np.repeat(np.arange(len(gold)), np.diff(e))
                features.append(x)
                labels.append(p == gold[q])
        model = fit_classifier(np.concatenate(features), np.concatenate(labels))
        model.booster_.save_model(str(OUT / "full_model.txt"))
        train, test = (records(DATA / name) for name in ("train_gold.json", "test_queries.json"))
        if not np.array_equal(qids, [row["query_id"] for row in test]):
            raise ValueError("Official test query order differs from reference scores")
        lookup = {item: i for i, item in enumerate(ids)}
        refs = np.full(len(ids), -1, dtype=np.int64)
        for index, row in enumerate(train):
            refs[lookup[row["item_id"]]] = index
        if np.any(refs[pool] < 0):
            raise ValueError("A test candidate has no indexed reference reviews")
        reviews = [review for row in train for review in row["reviews"]]
        test_reviews = [review for row in test for review in row["reviews"]]
        vectorizer = HashingVectorizer(ngram_range=(2, 3), token_pattern=TOKEN, n_features=2**20,
                                      alternate_sign=False, norm=None, dtype=np.float32)
        counts = vectorizer.transform(words(r) for r in reviews)
        tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
        matrix = vstack((tfidf.transform(counts, copy=False),
                         tfidf.transform(vectorizer.transform(words(r) for r in test_reviews), copy=False)),
                        format="csr")
        dates = np.array([r["timestamp"]/86400000. for r in reviews+test_reviews], np.float32)
        ratings = np.array([r["rating"] for r in reviews+test_reviews], np.float32)
        q = np.repeat(np.arange(len(qids)), np.diff(ends))[needed]+len(train)
        probabilities = np.zeros(len(pool), dtype=np.float32)
        print("Eligible test pairs", int(needed.sum()), "/", len(pool), flush=True)
        # Keep the same two-review/three-reference construction and cover every view.
        for i in range(5):
            q_view = np.array([i, (i+1)%5])
            r_view = np.setdiff1d(np.arange(5), q_view)
            x = phrase_pairs(matrix, dates, ratings, q, refs[pool[needed]], q_view, r_view)
            probabilities[needed] += model.booster_.predict(x)/5
            print("Test review view", i+1, "/ 5", flush=True)
        np.savez_compressed(cache, qids=qids, pool=pool, ends=ends, needed=needed, probabilities=probabilities)
    result = choose_swaps(anchor, pool, ends, base, paired, probabilities, "concordant")
    if not np.array_equal(known[result], known[anchor]) or (result != anchor).sum(1).max() > 1:
        raise ValueError("The indexed guard must change at most one candidate and preserve slot types")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"queries": len(qids), "changed_queries": int((result != anchor).any(1).sum()),
              "sha256": digest, "submission": SUBMISSION.as_posix(), "seconds": time.perf_counter()-started,
              "rule": "concordant", "kaggle_public_recall_at_10": None}
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
