"""Check the frozen C02 exchange on a disjoint product split with fresh proxy rankers."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier, LGBMRanker
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from attribute_ranker import pair_features, product_evidence, review_evidence
from attribute_residual import recover
from lexical_residual import DATA, TOKEN, prune, scaled
from main import bm25_index, catalog_texts, queries, records, top, words
from retrieval_audit import V04, describe, ranks_of, update_experiments
from retrieval_ranker import normalize

OUT = Path("outputs/v32_attribute_confirmation")
WIDTH = 160
FIT = 3000
HELD = 2000
SEED = 3202


def split():
    labeled = records(DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        previous = set(saved["query_ids"].tolist())
        ids = saved["item_ids"]
    old_products = {row["item_id"] for row in labeled if row["query_id"] in previous}
    eligible = [row for row in labeled if row["item_id"] not in old_products]
    if len({row["item_id"] for row in eligible}) != len(eligible):
        raise ValueError("This fixed-size proxy benchmark expects one query per product")
    fit, held = next(GroupShuffleSplit(n_splits=1, train_size=FIT, test_size=HELD,
                                      random_state=SEED).split(
        eligible, groups=[row["item_id"] for row in eligible]))
    rows = [eligible[i] for i in np.r_[fit, held]]
    fit_products = {row["item_id"] for row in rows[:FIT]}
    held_products = {row["item_id"] for row in rows[FIT:]}
    if fit_products & held_products or held_products & old_products:
        raise ValueError("The development and earlier experiment products must be disjoint")
    return ids, rows


def build(ids, rows):
    started = time.perf_counter()
    catalog = records(DATA / "catalog.json")
    if not np.array_equal(ids, [row["item_id"] for row in catalog]):
        raise ValueError("Proxy catalog must use the existing product IDs")
    title = [words(row["title"]) for row in catalog]
    lexical = CountVectorizer(token_pattern=TOKEN, dtype=np.float32, min_df=2, max_df=.20,
                              max_features=75000)
    corpus = lexical.fit_transform(catalog_texts(catalog))
    b_index = bm25_index(corpus)
    tf = TfidfTransformer(sublinear_tf=True).fit(corpus)
    t_index = tf.transform(lexical.transform(title)).T.tocsr()
    freq = np.bincount(corpus.indices, minlength=corpus.shape[1])
    weights = np.log1p(len(catalog)/(1+freq))
    del corpus
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, max_df=.28,
                            max_features=120000, dtype=np.float32, sublinear_tf=True)
    c_index = chars.fit_transform(title).T.tocsr()
    joined = queries(rows)
    query = prune(lexical.transform(joined), 160, weights)
    char_query = prune(chars.transform(joined), 200)
    title_query = tf.transform(query)
    views = prune(lexical.transform([words(r) for row in rows for r in row["reviews"]]), 56, weights)
    view_query = tf.transform(views)
    pool = np.empty((len(rows), WIDTH), dtype=np.int32)
    scores = np.empty((len(rows), WIDTH, 9), dtype=np.float32)
    evidence = [product_evidence(row) for row in catalog]
    count = Counter(token for product in evidence for token in product[0])
    idf = {token: np.log1p(len(catalog)/(1+freq)) for token, freq in count.items()}
    totals = [sum(idf[token] for token in product[0]) for product in evidence]
    attrs = np.empty((len(rows), WIDTH, 17), dtype=np.float32)
    for start in range(0, len(rows), 16):
        stop = min(start+16, len(rows))
        batch = slice(start, stop)
        bm25 = scaled((query[batch] @ b_index).toarray())
        match_title = (title_query[batch] @ t_index).toarray()
        char = (char_query[batch] @ c_index).toarray()
        review = (view_query[start*5:stop*5] @ t_index).toarray().reshape(stop-start, 5, -1)
        ordered = np.sort(review, axis=1)
        best = ordered[:, -1]
        top_two = ordered[:, -2:].mean(1)
        first_stage = .32*bm25+.24*scaled(match_title)+.22*scaled(char)+.22*scaled(top_two)
        choices = top(first_stage, WIDTH)
        pool[batch] = choices
        for j, raw in enumerate((first_stage, bm25, match_title, char, best, top_two,
                                 review.mean(1), review.std(1), (review >= .10).sum(1))):
            scores[batch, :, j] = np.take_along_axis(raw, choices, axis=1)
        for q, choice in enumerate(choices, start):
            query_evidence = review_evidence(rows[q])
            attrs[q] = [pair_features(query_evidence, evidence[i], idf, totals[i]) for i in choice]
        if stop % 1000 == 0:
            print("Proxy shortlist", stop, "/", len(rows), flush=True)
    return pool, scores, attrs, time.perf_counter()-started


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids, rows = split()
    qids = np.array([row["query_id"] for row in rows])
    id_key = hashlib.sha256(ids.tobytes()).hexdigest()
    cache = OUT / "candidates.npz"
    if cache.exists():
        with np.load(cache) as data:
            if not np.array_equal(qids, data["qids"]) or data["id_key"].item() != id_key:
                raise ValueError("Proxy cache differs from the frozen development split")
            pool, scores, attrs, seconds = (data[name] for name in ("pool", "scores", "attrs", "seconds"))
    else:
        pool, scores, attrs, seconds = build(ids, rows)
        with cache.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, qids=qids, id_key=id_key, pool=pool, scores=scores,
                                attrs=attrs, seconds=seconds)
        cache.with_suffix(".tmp").replace(cache)
    lookup = {item: i for i, item in enumerate(ids)}
    gold = np.array([lookup[row["item_id"]] for row in rows])
    y = pool == gold[:, None]
    lexical = scores
    attributed = np.concatenate((scores, attrs), axis=-1)
    fit = np.arange(FIT)
    informative = fit[y[fit].any(1)]
    common = dict(n_estimators=125, learning_rate=.055, num_leaves=23, n_jobs=4,
                  min_child_samples=55, random_state=SEED, verbosity=-1, deterministic=True, force_col_wise=True)
    started = time.perf_counter()
    baseline = LGBMClassifier(**common).fit(lexical[:FIT].reshape(-1, lexical.shape[-1]),
                                          y[:FIT].ravel().astype(np.int8))
    ranker = LGBMRanker(**common, lambdarank_truncation_level=12).fit(
        attributed[informative].reshape(-1, attributed.shape[-1]), y[informative].ravel().astype(np.int8),
        group=[WIDTH]*len(informative))
    fit_seconds = time.perf_counter()-started
    started = time.perf_counter()
    prior = normalize(baseline.booster_.predict(lexical[FIT:].reshape(-1, lexical.shape[-1]),
                                               raw_score=True).reshape(HELD, WIDTH))
    support = ranker.booster_.predict(attributed[FIT:].reshape(-1, attributed.shape[-1]),
                                     raw_score=True).reshape(HELD, WIDTH)
    candidates = pool[FIT:]
    initial = np.take_along_axis(candidates, np.lexsort((candidates, -prior), axis=1)[:, :10], axis=1)
    revised = recover(candidates, candidates, attributed[FIT:], support, initial,
                      np.zeros(len(ids), dtype=bool), prior)
    inference_seconds = time.perf_counter()-started
    old, new = ranks_of(initial, gold[FIT:]), ranks_of(revised, gold[FIT:])
    row = describe("c02_proxy_holdout", new, 10, old, "independent_proxy", "development",
                   "python attribute_holdout.py", candidate_hit=y[FIT:].any(1))
    discordant = row["new_hits"]+row["lost_hits"]
    row.update(baseline_r10=float((old <= 10).mean()), candidate_r100=float(y[FIT:, :100].any(1).mean()),
               candidate_r160=float(y[FIT:].any(1).mean()), swaps=int((initial != revised).any(1).sum()),
               p_exact=float(binomtest(row["new_hits"], discordant).pvalue) if discordant else 1.,
               fit_queries=FIT, validation_queries=HELD, seed=SEED, retrieval_seconds=float(seconds),
               train_seconds=fit_seconds, inference_seconds=inference_seconds,
               baseline_model="fresh lexical LightGBM proxy", prior_experiments_overlap=0)
    np.savez_compressed(OUT / "query_ranks.npz", qids=qids[FIT:], before=old, after=new)
    (OUT / "metrics.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
    update_experiments([row])
    print(row, flush=True)


if __name__ == "__main__":
    main()
