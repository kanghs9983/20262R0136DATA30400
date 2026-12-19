"""Check whether catalog text can predict the review timeline of an unindexed product."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from cold_ranking import normalized
from main import records, words
from memory_expansion import fit_model
from review_metadata_ranker import JOINT_OUT, V18, V04, DATA, metadata


OUT = Path("outputs/v22_metadata_allocation")


def catalog_vectors(catalog):
    descriptions = [f"{words(r['title'])} {words(r['title'])} {words(r['store'])} "
                    f"{words(r['features'])[:600]}" for r in catalog]
    words_index = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_df=.65,
                                  max_features=90000, dtype=np.float32).fit_transform(descriptions)
    chars_index = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=4,
                                  max_features=65000, dtype=np.float32).fit_transform(
        f"{words(r['title'])} {words(r['store'])}" for r in catalog)
    return hstack((words_index, chars_index*.6), format="csr")


def timeline(matrix, fit, training_times):
    target = np.quantile(training_times, [.15, .5, .85], axis=1).T.astype(np.float32)
    model = Ridge(alpha=8., solver="lsqr", tol=.003).fit(matrix[fit], target)
    return model.predict(matrix), np.median(target[:, 1])


def features(query_time, candidate_time):
    median = np.median(query_time, axis=1, keepdims=True)
    first, last = query_time.min(1, keepdims=True), query_time.max(1, keepdims=True)
    early, center, late = np.moveaxis(candidate_time, 2, 0)
    delta = median-center
    extent = (late-early).clip(min=30.)
    outside = np.maximum(np.maximum(early-median, median-late), 0)
    return np.stack((np.log1p(abs(delta)), delta/extent, np.log1p(outside),
                     np.log1p(abs(first-early)), np.log1p(abs(last-late)),
                     np.log1p(extent)), axis=2).astype(np.float32)


def refine(items, known, anchors, score, prior, weight, margin):
    available = ~known[items]
    member = (items[:,:,None] == anchors[:,None,:]).any(2)
    outside, inside = available&~member, available&member
    rows = np.arange(len(items))
    learned = normalized(items, score, available)
    old = normalized(items, prior, available)
    combined = (1-weight)*old + weight*learned
    add = np.where(outside, combined, -np.inf).argmax(1)
    drop = np.where(inside, combined, np.inf).argmin(1)
    supported = outside[rows,add] & inside[rows,drop]
    change = supported & (combined[rows,add] > combined[rows,drop]+margin)
    chosen = rows[change]
    position = (anchors[chosen] == items[chosen,drop[chosen],None]).argmax(1)
    ranked = anchors.copy()
    ranked[chosen,position] = items[chosen,add[chosen]]
    return ranked


def evaluate(items, gold, known, anchors, score, prior, folds):
    before = (anchors == gold[:,None]).any(1)
    report = {}
    for weight in (.25, .5, .75):
        for margin in (.03, .08, .15):
            ranked = refine(items,known,anchors,score,prior,weight,margin)
            hit = (ranked == gold[:,None]).any(1)
            report[f"{weight}/{margin}"] = {"hits": int(hit.sum()), "gained": int((hit&~before).sum()),
                "lost": int((before&~hit).sum()), "folds": [int(hit[t].sum()-before[t].sum()) for _,t in folds]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--reference-labels", type=Path, help="Fit-only reference rows used for target inference")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    items,gold,fit = validation_inputs(V04/"valid_features.npz", DATA/"train_gold.json")
    with np.load(V04/"valid_features.npz") as saved:
        ids,qids = saved["item_ids"],saved["query_ids"]
        retrieval = saved["X"].reshape(*items.shape,-1)
    with np.load(V18/"adaptive_oof_scores.npz") as saved:
        if not np.array_equal(saved["items"],items) or not np.array_equal(saved["gold"],gold):
            raise ValueError("Validation caches disagree")
        known,anchors,prior = saved["cold_known"],saved["cold_anchor"],saved["cold_prob"]
    catalog = records(DATA/"catalog.json")
    labeled = records(DATA/"train_gold.json")
    assert ids.tolist() == [row["item_id"] for row in catalog]
    by_product = {row["item_id"]:row for row in labeled}
    by_query = {row["query_id"]:row for row in labeled}
    query_dates = metadata([by_query[qid] for qid in qids])[:,:,0]
    fitting_dates = metadata([by_product[ids[i]] for i in fit])[:,:,0]
    matrix = catalog_vectors(catalog)
    predicted,center = timeline(matrix, fit, fitting_dates)
    date_features = features(query_dates,predicted[items])
    mask = ~known[items]
    truth = items == gold[:,None]
    dated = np.concatenate((retrieval,date_features),axis=2)
    if args.export_test:
        model = fit_model(dated[mask],truth[mask])
        with np.load(JOINT_OUT/"test_scores.npz") as saved:
            test_items,test_qids = saved["items"],saved["qids"]
        with np.load(V04/"test_features.npz") as cached:
            if (not np.array_equal(cached["items"],test_items.ravel())
                    or not np.array_equal(cached["query_ids"],test_qids)):
                raise ValueError("Test retrieval features do not match test candidate IDs")
            test_retrieval = cached["X"].reshape(*test_items.shape,-1)
        test_rows = records(DATA/"test_queries.json")
        if test_qids.tolist() != [r["query_id"] for r in test_rows]:
            raise ValueError("Test query order differs from the features")
        labeled_at = {k:i for i,k in enumerate(ids)}
        reference = records(args.reference_labels) if args.reference_labels is not None else labeled
        label_ids = [labeled_at[r["item_id"]] for r in reference]
        history,_ = timeline(matrix,label_ids,metadata(reference)[:,:,0])
        date = metadata(test_rows)[:,:,0]
        scores = np.empty(test_items.shape,dtype=np.float32)
        for start in range(0,len(test_items),512):
            section = slice(start,start+512)
            w = np.concatenate((test_retrieval[section],features(date[section],history[test_items[section]])),axis=2)
            scores[section] = model.booster_.predict(w.reshape(-1,w.shape[-1]),raw_score=True).reshape(w.shape[:2])
        np.savez_compressed(OUT/"test_catalog_timeline.npz",items=test_items,qids=test_qids,scores=scores)
        print("Saved timeline scores for",len(test_items),"test queries",flush=True)
        return
    folds = list(GroupKFold(4).split(gold,groups=gold))
    report = {"queries":len(gold), "v18_hits":int((anchors==gold[:,None]).any(1).sum()),
              "date_mae_days":float(np.abs(predicted[gold,1]-np.median(query_dates,axis=1)).mean()),
              "median_date_mae_days":float(np.abs(center-np.median(query_dates,axis=1)).mean())}
    for name,x in (("retrieval",retrieval),("with_catalog_timeline",dated)):
        p = np.empty(items.shape,dtype=np.float32)
        for train,held in folds:
            active = mask[train]
            model = fit_model(x[train][active],truth[train][active])
            p[held] = model.booster_.predict(x[held].reshape(-1,x.shape[-1]),raw_score=True).reshape(len(held),-1)
        trials = evaluate(items,gold,known,anchors,p,np.log(prior.clip(1e-7)),folds)
        report[name] = trials
        print(name, sorted(trials.items(),key=lambda r:-r[1]["hits"])[:3],flush=True)
    np.savez_compressed(OUT/"oof_catalog_timeline.npz",items=items,gold=gold,scores=p)
    (OUT/"catalog_timeline_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Timeline MAE:",report["date_mae_days"],"median-only MAE:",report["median_date_mae_days"],flush=True)


if __name__ == "__main__":
    main()
