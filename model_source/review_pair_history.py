"""Rerank indexed candidates using the agreement of text and dates in review pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from catalog_history import v22_cases
from main import records
from memory_expansion import fit_model, swap
from metadata_allocation import OUT as V22
from review_memory import embed, load_memory, review_mask, review_matrix
from review_metadata_ranker import DATA, JOINT_OUT, MEMORY_OUT, OUT as V21, V04, metadata, metadata_features


OUT = Path("outputs/v23_review_pair_history")


def embeddings(rows, model, tfidf, vectorizer):
    matrix = tfidf.transform(review_matrix(vectorizer, rows, review_mask(rows)))
    return embed(model, matrix, document=False).reshape(len(rows), 5, -1)


def pair_features(query, refs, query_meta, ref_meta, rows, references):
    output = np.empty((len(rows), 14), dtype=np.float32)
    for first in range(0, len(rows), 8192):
        window = slice(first, first + 8192)
        take, index = rows[window], references[window]
        cosine = np.einsum("bqd,brd->bqr", query[take], refs[index])
        a, b = query_meta[take], ref_meta[index]
        dates = np.abs(a[:, :, None, 0] - b[:, None, :, 0])
        most_similar = cosine.argmax(2, keepdims=True)
        closest = dates.argmin(2, keepdims=True)
        scores = [
            np.take_along_axis(cosine, closest, axis=2).mean((1, 2)),
            np.log1p(np.take_along_axis(dates, most_similar, axis=2)).mean((1, 2)),
        ]
        for scale in (90, 365):
            joint = cosine + .35 * np.exp(-dates / scale)
            best = joint.argmax(2, keepdims=True)
            independent = joint.max(2).mean(1)
            matching = joint[:, 0, :, None] + joint[:, 1, None, :]
            distinct = np.where(np.eye(joint.shape[2], dtype=bool), -np.inf, matching).max((1, 2)) / 2
            scores.extend((joint.max((1, 2)), independent, distinct - independent,
                           np.take_along_axis(cosine, best, axis=2).mean((1, 2))))
        # Compare ratings and voting metadata on the pairs selected with the wider window.
        for col in (1, 2, 3):
            difference = np.abs(a[:, :, None, col] - b[:, None, :, col])
            scores.append(np.take_along_axis(difference, best, axis=2).mean((1, 2)))
        scores.append(np.log1p(np.take_along_axis(dates, best, axis=2)).mean((1, 2)))
        output[window] = np.column_stack(scores)
    return output


def features(query, ref, q_meta, r_meta, indexed, pool, ends, memory, catalog_size, extra=None):
    lookup = np.full(catalog_size, -1, dtype=np.int32)
    lookup[indexed] = np.arange(len(indexed))
    rows = np.repeat(np.arange(len(query)), np.diff(ends))
    pairs = pair_features(query, ref, q_meta, r_meta, rows, lookup[pool])
    simple = metadata_features(q_meta, r_meta, indexed, pool, ends, catalog_size)
    columns = [memory, simple, pairs]
    if extra is not None:
        columns.append(extra(q_meta, r_meta, rows, lookup[pool]))
    return np.column_stack(columns)


def validation_views(items, gold, fit, embeddings_by_item, meta_by_item, catalog_size, extra=None):
    with np.load(V22 / "oof_scores.npz") as saved:
        known = saved["main_known"]
        order = np.random.default_rng(437).permutation(len(gold))[:len(gold)//2]
        for name, indexed, query_view, ref_view, cache in (
            ("main", np.r_[fit, gold[order]], [3, 4], [0, 1, 2], MEMORY_OUT / "validation_features.npz"),
            ("alternate", np.r_[fit, gold[~known[gold]]], [0, 4], [1, 2, 3], V21 / "alternate_review_features.npz"),
        ):
            with np.load(cache) as raw:
                pool, ends, memory = (raw[key] for key in ("pool", "ends", "x"))
            if not (np.array_equal(saved[name + "_pool"], pool) and np.array_equal(saved[name + "_ends"], ends)):
                raise ValueError(f"The {name} review pool differs from v22")
            x = features(embeddings_by_item[gold][:, query_view], embeddings_by_item[indexed][:, ref_view],
                         meta_by_item[gold][:, query_view], meta_by_item[indexed][:, ref_view],
                         indexed, pool, ends, memory, catalog_size, extra)
            yield name, pool, ends, x, saved[name + "_memory"]


def evaluate(items, gold, views):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    with np.load(V22 / "oof_catalog_timeline.npz") as saved:
        cases = v22_cases(items, gold, saved["scores"])
    row_index = {name: np.repeat(np.arange(len(gold)), np.diff(view[1])) for name, view in views.items()}
    train_pool, _, train_x, _ = views["main"]
    target = train_pool == gold[row_index["main"]]
    updated = {name: np.empty(len(view[0]), dtype=np.float32) for name, view in views.items()}
    for train, held in folds:
        learn = np.isin(row_index["main"], train)
        model = fit_model(train_x[learn], target[learn])
        for name, (_, _, x, _) in views.items():
            take = np.isin(row_index[name], held)
            updated[name][take] = model.booster_.predict(x[take])
    report = {}
    for name, (pool, ends, _, control) in views.items():
        known, anchor = cases[name]
        before = (anchor == gold[:, None]).any(1)
        trials = {}
        for weight in (0., .40, .70, 1.):
            score = (1-weight)*control + weight*updated[name]
            for margin in (.008, .025, .055):
                output = swap(pool, ends, anchor, known, score, margin, compare_all=True)
                hit = (output == gold[:, None]).any(1)
                trials[f"{weight}/{margin}"] = {"hits": int(hit.sum()), "gained": int((hit & ~before).sum()),
                    "lost": int((before & ~hit).sum()), "folds": [int(hit[t].sum()-before[t].sum()) for _, t in folds]}
        report[name] = {"v22_hits": int(before.sum()), "trials": trials}
        print(name, int(before.sum()), sorted(trials.items(), key=lambda p: -p[1]["hits"])[:5], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def export(train, gold, indexed, e, meta, model, tfidf, vectorizer, catalog_size):
    pool, ends, x, _ = train
    truth = pool == np.repeat(gold, np.diff(ends))
    control = fit_model(x[:, :-14], truth)
    paired = fit_model(x, truth)
    with np.load(JOINT_OUT / "test_review_evidence.npz") as saved:
        items, qids, pool, ends, memory, known = (saved[k] for k in ("items", "qids", "pool", "ends", "memory", "known"))
    if not np.array_equal(np.sort(indexed), np.flatnonzero(known)):
        raise ValueError("Test reference coverage has changed")
    queries = records(DATA / "test_queries.json")
    if qids.tolist() != [row["query_id"] for row in queries]:
        raise ValueError("Test reviews are out of order")
    query, dates = embeddings(queries, model, tfidf, vectorizer), metadata(queries)
    old, new = np.zeros(len(pool), dtype=np.float32), np.zeros(len(pool), dtype=np.float32)
    for offset in range(5):
        q = (offset + np.arange(2)) % 5
        r = (offset + np.arange(3)) % 5
        x = features(query[:, q], e[indexed][:, r], dates[:, q], meta[indexed][:, r], indexed,
                     pool, ends, memory, catalog_size)
        old += control.booster_.predict(x[:, :-14]) / 5
        new += paired.booster_.predict(x) / 5
        print("Scored review view", offset+1, flush=True)
    np.savez_compressed(OUT / "test_scores.npz", items=items, qids=qids, pool=pool, ends=ends,
                        known=known, control=old, paired=new)


def encoder(fit):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    warm = np.sort(np.random.default_rng(771).choice(len(fit), 1000, replace=False))
    model, tfidf = load_memory(Path("outputs/v11_memory/memory_model.pt"), fit, warm, device)
    vectorizer = HashingVectorizer(n_features=2**16, ngram_range=(1, 2), norm=None,
        alternate_sign=False, dtype=np.float32, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    return model, tfidf, vectorizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--fit-references", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        ids = saved["item_ids"]
    labeled = records(DATA / "train_gold.json")
    item_at = {item: i for i, item in enumerate(ids)}
    indexed = np.array([item_at[row["item_id"]] for row in labeled])
    model, tfidf, vectorizer = encoder(fit)
    e = np.zeros((len(ids), 5, 96), dtype=np.float32)
    meta = np.zeros((len(ids), 5, 4), dtype=np.float32)
    e[indexed], meta[indexed] = embeddings(labeled, model, tfidf, vectorizer), metadata(labeled)
    views = dict((name, rest) for name, *rest in validation_views(items, gold, fit, e, meta, len(ids)))
    if args.export_test:
        export(views["main"], gold, fit if args.fit_references else indexed, e, meta, model, tfidf, vectorizer, len(ids))
    else:
        evaluate(items, gold, views)


if __name__ == "__main__":
    main()
