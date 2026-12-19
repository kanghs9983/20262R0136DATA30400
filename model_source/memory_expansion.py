"""Find products outside the shortlist using independent reviews of the same item."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from main import catalog_texts, records, submit, words
from review_memory import (candidate_scores, embed, load_memory, pooled, reorder_known,
                           review_mask, review_matrix)
from v04_rival_fusion import load_test_scores, rank_unseen, read_anchors
from v08_variant_fusion import adjust, rival_evidence


OUT = Path("outputs/v15_memory_expansion")
DATA = Path("data")
V08 = Path("outputs/v08")


def top_sparse(matrix, width):
    candidates = np.full((matrix.shape[0], width), -1, dtype=np.int32)
    best = np.zeros((len(candidates), width), dtype=np.float32)
    for i, (left, right) in enumerate(zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True)):
        values = matrix.data[left:right]
        order = np.argpartition(-values, min(width, len(values))-1)[:width] if len(values) else []
        if len(order):
            order = order[np.argsort(-values[order], kind="stable")]
            candidates[i, :len(order)] = matrix.indices[left:right][order]
            best[i, :len(order)] = values[order]
    return candidates, best


@torch.inference_mode()
def extract(catalog, fit, indexed, references, queries, items, base, anchor, simulate):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    warm = np.sort(np.random.default_rng(771).choice(len(fit), 1000, replace=False))
    model, idf = load_memory(Path("outputs/v11_memory/memory_model.pt"), fit, warm, device)
    vec = HashingVectorizer(n_features=2**16, ngram_range=(1, 2), norm=None, alternate_sign=False,
        dtype=np.float32, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")

    def encode(rows):
        mask = review_mask(rows)
        vectors = embed(model, idf.transform(review_matrix(vec, rows, mask)), document=False)
        return torch.as_tensor(vectors.reshape(len(rows), 5, -1), device=device), torch.as_tensor(mask, device=device)

    reference, rmask = encode(references)
    query, qmask = encode(queries)
    docs = torch.as_tensor(embed(model, idf.transform(vec.transform(catalog_texts(catalog))),
                                 document=True), device=device)
    centers = pooled(query, qmask)
    ref_centers = pooled(reference, rmask)
    ref_docs = docs[indexed]
    ref_pos = np.full(len(catalog), -1, dtype=np.int32)
    ref_pos[indexed] = np.arange(len(indexed))
    known = ref_pos >= 0
    if simulate:
        meta, memory = candidate_scores(query, qmask, items, docs, reference, rmask,
                                         torch.as_tensor(ref_pos, device=device))
        anchor = reorder_known(items, base, .65*memory+.35*meta, anchor, known, .75)

    lex = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=.3, sublinear_tf=True,
                          dtype=np.float32)
    reference_words = lex.fit_transform(words(r["reviews"]) for r in references)
    query_words = lex.transform(words(r["reviews"]) for r in queries)
    by_ref = reference_words.T.tocsr()
    print(f"Searching {len(indexed):,} review groups for {len(queries):,} queries", flush=True)
    candidates, features, offsets = [], [], [0]
    for start in range(0, len(items), 96):
        stop = min(start + 96, len(items))
        dense = (.8 * (centers[start:stop] @ ref_centers.T) +
                 .2 * (centers[start:stop] @ ref_docs.T))
        dense_values, dense_idx = dense.topk(32, dim=1)
        lexical, lexical_values = top_sparse(query_words[start:stop] @ by_ref, 32)
        dense_top = dense_values.cpu().numpy()
        dense_idx = dense_idx.cpu().numpy()
        for row in range(start, stop):
            j = row - start
            base_items = items[row]
            base_rank = np.lexsort((base_items, -base[row]))
            by_item = {item: rank for rank, item in enumerate(base_items[base_rank])}
            pool = np.unique(np.r_[base_items[known[base_items]], indexed[dense_idx[j]],
                                    indexed[lexical[j, lexical[j] >= 0]]])
            candidates.append(pool)
            offsets.append(offsets[-1] + len(pool))
            position = ref_pos[pool]
            pooled_scores = dense[j, position].cpu().numpy()
            pairs = (query[row] @ reference[position].transpose(1, 2)).masked_fill(~rmask[position, None], -1)
            cover = pairs.max(dim=-1).values[:, qmask[row]]
            ordered_cover = cover.sort(dim=1, descending=True).values
            exact = (query_words[row] @ reference_words[position].T).toarray().ravel()
            rank = np.array([by_item.get(item, len(base_items)) for item in pool])
            doc_score = (docs[pool] @ centers[row]).cpu().numpy()
            original_scores = base[row, base_rank]
            spread = max(float(original_scores[9] - original_scores[29]), .05)
            prior = (original_scores[rank.clip(max=len(base_items)-1)] - original_scores[9]) / spread
            features.append(np.column_stack((
                pooled_scores, dense_top[j, 0]-pooled_scores, pooled_scores-dense_top[j, 9],
                exact, lexical_values[j, 0]-exact, exact-lexical_values[j, 9],
                cover.mean(1).cpu().numpy(), ordered_cover[:, 0].cpu().numpy(),
                ordered_cover[:, min(1, cover.shape[1]-1)].cpu().numpy(),
                doc_score, rank, prior, np.isin(pool, anchor[row]), known[anchor[row]].sum() * np.ones(len(pool)),
            )))
    return np.concatenate(candidates), np.vstack(features), np.asarray(offsets), anchor, known


def fit_model(features, target):
    return LGBMClassifier(n_estimators=150, learning_rate=.04, num_leaves=15,
        min_child_samples=75, colsample_bytree=.8, reg_lambda=8, random_state=713,
        verbosity=-1, n_jobs=4).fit(features, target)


def swap(pool, offsets, anchors, known, probabilities, margin, compare_all=False):
    output = anchors.copy()
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        row = anchors[i]
        candidates, p = pool[start:stop], probabilities[start:stop]
        absent = ~np.isin(candidates, row)
        new = np.where(absent, p, -1).argmax()
        known_slots = np.flatnonzero(known[row])
        if len(known_slots):
            incumbents = np.searchsorted(candidates, row[known_slots])
            if not np.array_equal(candidates[incumbents], row[known_slots]):
                raise ValueError("A selected indexed product is missing from the candidate pool")
            weakest = p[incumbents].argmin() if compare_all else -1
            pos = known_slots[weakest]
            if absent[new] and p[new] > p[incumbents[weakest]] + margin:
                output[i, pos] = candidates[new]
    return output


def run(predict):
    catalog = records(DATA / "catalog.json")
    labeled = records(DATA / "train_gold.json")
    cache = Path("outputs/v04")
    items, gold, fit = validation_inputs(cache / "valid_features.npz", DATA / "train_gold.json")
    ids = np.array([r["item_id"] for r in catalog])
    by_id = {r["item_id"]: r for r in labeled}
    OUT.mkdir(parents=True, exist_ok=True)
    feature_file = OUT / "validation_features.npz"
    if predict:
        items, qids, score_ids, base, rivals = load_test_scores(V08)
        queries = records(DATA / "test_queries.json")
        if not np.array_equal(ids, score_ids) or qids.tolist() != [r["query_id"] for r in queries]:
            raise ValueError("Test cache mismatch")
        anchor = read_anchors(Path("submission/v11_review_memory/2024320335_final.csv"), qids, ids)
        indexed = np.flatnonzero(np.isin(ids, list(by_id)))
        pool, x, ends, anchor, known = extract(catalog, fit, indexed, [by_id[ids[i]] for i in indexed],
                                               queries, items, .7*base+.3*rivals, anchor, False)
        with np.load(feature_file) as data:
            model = fit_model(data["x"], data["target"])
        ranked = swap(pool, ends, anchor, known, model.booster_.predict(x), .025, compare_all=True)
        if not np.array_equal(ranked[~known[anchor]], anchor[~known[anchor]]):
            raise ValueError("An unseen-product slot changed")
        path = Path("submission/v15_memory_expansion/2024320335_final.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        submit(None, path, qids, ids[ranked])
        check(path, DATA)
        changed = (ranked != anchor).any(1)
        new_items = ranked[ranked != anchor]
        outside = ~(items[changed] == new_items[:, None]).any(1)
        changes = {"queries": len(ranked), "changed_memberships": int(changed.sum()),
                   "new_items_outside_shortlist": int(outside.sum())}
        (OUT / "prediction_changes.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
        print(changes, flush=True)
        return

    if not feature_file.exists():
        with np.load(cache / "valid_features.npz") as data:
            qids = data["query_ids"]
            assert np.array_equal(ids, data["item_ids"])
        held = [by_id[ids[i]] for i in gold]
        assert qids.tolist() == [r["query_id"] for r in held]
        has_reference = np.random.default_rng(437).permutation(len(gold))[:len(gold)//2]
        warm_gold = gold[has_reference]
        retained = np.r_[fit, warm_gold]
        refs = [by_id[ids[i]] for i in fit] + [
            {"reviews": held[i]["reviews"][:3] + ["", ""]} for i in has_reference]
        queries = [{"reviews": ["", "", ""] + r["reviews"][3:]} for r in held]
        baseline = np.load(cache / "oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
        rival = np.load(V08 / "oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
        base = .7*baseline+.3*rival
        evidence = rival_evidence(V08 / "valid_rivals.npz", qids, items)
        adjusted = adjust(items, base, evidence, catalog, held)
        anchors = np.take_along_axis(items, np.lexsort((items,-baseline), axis=1)[:, :10], axis=1)
        anchors = rank_unseen(items, adjusted, anchors, np.isin(np.arange(len(ids)),fit))
        pool, x, ends, anchor, known = extract(catalog, fit, retained, refs, queries, items, base, anchors, True)
        target = pool == np.repeat(gold, np.diff(ends))
        np.savez_compressed(feature_file, pool=pool, x=x, ends=ends, anchor=anchor, known=known, target=target)

    with np.load(feature_file) as data:
        pool, x, ends, anchor, known, target = (data[k] for k in ("pool","x","ends","anchor","known","target"))
    row = np.repeat(np.arange(len(gold)), np.diff(ends))
    probability = np.zeros(len(x))
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for train, test in folds:
        a, b = np.isin(row, train), np.isin(row, test)
        probability[b] = fit_model(x[a], target[a]).booster_.predict(x[b])
    old = (anchor == gold[:, None]).any(1)
    report = {"baseline": int(old.sum()), "queries": len(gold), "indexed_gold": int(known[gold].sum()),
              "extra_candidate_hits": int((known[gold] & ~(items == gold[:, None]).any(1))[row[target]].sum()),
              "last_slot": {}, "lowest_probability_slot": {}}
    for name, compare_all in (("last_slot", False), ("lowest_probability_slot", True)):
        for threshold in (.025, .075, .15):
            after = swap(pool, ends, anchor, known, probability, threshold, compare_all)
            hit = (after == gold[:, None]).any(1)
            report[name][threshold] = dict(hits=int(hit.sum()), gained=int((hit & ~old).sum()),
                lost=int((old & ~hit).sum()), folds=[int(hit[t].sum()-old[t].sum()) for _,t in folds],
                changed=int((after != anchor).any(1).sum()),
                gained_outside=int((hit & ~old & ~(items == gold[:,None]).any(1)).sum()))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true")
    run(parser.parse_args().predict)
