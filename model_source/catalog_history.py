"""Predict temporal and rating distributions from similar indexed catalog items."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

from audit_ranker import validation_inputs
from catalog_timeline import catalog_vectors, features as ridge_features, refine, timeline
from catalog_views import prepare_catalog
from main import records, words
from memory_expansion import fit_model
from metadata_allocation import OUT as V22, admit_extra, classify_slots
from review_metadata_ranker import DATA, JOINT_OUT, V18, V04, metadata


OUT = Path("outputs/v23_catalog_history")


def date_bins(times, origin, n_bins):
    return np.floor((times-origin)/120).astype(np.int32).clip(0,n_bins-1)


def histograms(reviews, origin, n_bins):
    time = date_bins(reviews[:,:,0],origin,n_bins)
    star = reviews[:,:,1].astype(np.int32)-1
    date_hist = (time[:,:,None]==np.arange(n_bins)).mean(1).astype(np.float32)
    ratings = (star[:,:,None]==np.arange(5)).mean(1).astype(np.float32)
    return date_hist,ratings


@torch.inference_mode()
def neighbors(vectors, stores, indexed, device):
    vectors = torch.as_tensor(vectors,device=device)
    brand = torch.as_tensor(stores,device=device)
    refs = vectors[indexed]
    ref_store = brand[indexed]
    position = np.full(len(vectors),-1,dtype=np.int32)
    position[indexed] = np.arange(len(indexed))
    all_neighbors, all_weights = [], []
    for first in range(0,len(vectors),256):
        batch = vectors[first:first+256]
        current = brand[first:first+len(batch)]
        scores = batch @ refs.T
        scores += .08*((current[:,None]==ref_store[None,:]) & (current[:,None]>=0))
        self_match = position[first:first+len(batch)]
        seen = np.flatnonzero(self_match>=0)
        scores[seen,self_match[seen]] = -torch.inf
        similarity,indices = scores.topk(32)
        all_neighbors.append(indices.cpu().numpy())
        all_weights.append(similarity.cpu().numpy())
    return np.vstack(all_neighbors),np.vstack(all_weights)


def profiles(vectors, stores, indexed, date_rows):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    near, similarity = neighbors(vectors,stores,indexed,device)
    origin = float(date_rows[:,:,0].min())-120
    bins = int((float(date_rows[:,:,0].max())-origin)/120)+3
    histories,ratings = histograms(date_rows,origin,bins)
    global_date = gaussian_filter1d(histories.mean(0),1.2)+1e-5
    global_date /= global_date.sum()
    estimated, star_prob, other = [], [], []
    for depth,temperature in ((8,.035),(32,.09)):
        weights = np.exp((similarity[:,:depth]-similarity[:,:1])/temperature)
        weights /= weights.sum(1,keepdims=True)
        selected = near[:,:depth]
        # Chunk the gathering step to keep memory bounded.
        date,star,refs = [],[],[]
        for start in range(0,len(vectors),1024):
            ids = selected[start:start+1024]
            w = weights[start:start+len(ids)]
            date.append(np.einsum("ij,ijk->ik",w,histories[ids]))
            star.append(np.einsum("ij,ijk->ik",w,ratings[ids]))
            refs.append(np.einsum("ij,ijk->ik",w,date_rows[ids,:,2:].mean(2)))
        date = gaussian_filter1d(np.vstack(date),1.2,axis=1)
        estimated.append(.92*date + .08*global_date)
        star_prob.append(.94*np.vstack(star)+.06*ratings.mean(0))
        other.append(np.vstack(refs))
    return origin,global_date,estimated,star_prob,other,similarity


def history_features(items, rows, profile):
    origin,background,dates,ratings,other,similarity = profile
    bins = date_bins(rows[:,:,0],origin,len(background))
    stars = rows[:,:,1].astype(np.int32)-1
    signals = []
    for date,rate,stats in zip(dates,ratings,other,strict=True):
        chosen = date[items[:,:,None],bins[:,None,:]]
        ratio = np.log(chosen/background[bins[:,None,:]])
        cdf = date.cumsum(1)
        half = (cdf<.5).sum(1)[items]*120+origin+60
        mean = ((np.arange(len(background))*120+origin+60)*date).sum(1)[items]
        expected = rate[items[:,:,None],stars[:,None,:]]
        helpful = np.abs(stats[items]-rows[:,None,:,2:].mean(2))
        signals.extend((np.log(chosen.clip(1e-8)).mean(2),ratio.mean(2),ratio.min(2),ratio.max(2),
                        np.log1p(np.abs(half-np.median(rows[:,:,0],axis=1)[:,None])),
                        np.log1p(np.abs(mean-rows[:,:,0].mean(1)[:,None])),
                        np.log(expected.clip(1e-8)).mean(2),helpful[:,:,0],helpful[:,:,1]))
    signals.extend((similarity[items,0],similarity[items,7],similarity[items,31]))
    return np.stack(signals,axis=2).astype(np.float32)


def v22_cases(items,gold,timeline_scores):
    result = {}
    with np.load(V22/"oof_scores.npz") as saved:
        if not np.array_equal(saved["items"],items) or not np.array_equal(saved["gold"],gold):
            raise ValueError("v22 and the history validation candidates differ")
        for name in ("main","alternate"):
            known,anchor,prior,local,joint,pool,ends,memory = (
                saved[name+"_"+key] for key in ("known","anchor","prior","local","joint","pool","ends","memory"))
            anchor = classify_slots(items,anchor,known,prior,local,joint,1.,.008,2,"both")
            anchor = refine(items,known,anchor,timeline_scores,np.log(prior.clip(1e-7)),.5,.03)
            anchor = admit_extra(items,anchor,known,pool,ends,memory)
            result[name] = known,anchor
    with np.load(V18/"adaptive_oof_scores.npz") as cold:
        known = cold["cold_known"]
        anchor = refine(items,known,cold["cold_anchor"],timeline_scores,
                        np.log(cold["cold_prob"].clip(1e-7)),.5,.03)
    result["cold"] = known,anchor
    return result


def validate(items,gold,score,timeline_scores,folds):
    cases = v22_cases(items,gold,timeline_scores)
    report = {}
    for name,(known,anchor) in cases.items():
        before = (anchor==gold[:,None]).any(1)
        trials = {}
        for weight in (.30,.55,.75,1.):
            for margin in (.035,.08,.15):
                ranked = refine(items,known,anchor,score,timeline_scores,weight,margin)
                hit = (ranked==gold[:,None]).any(1)
                trials[f"{weight}/{margin}"] = {"hits":int(hit.sum()),"gained":int((hit&~before).sum()),
                    "lost":int((before&~hit).sum()),"folds":[int(hit[t].sum()-before[t].sum()) for _,t in folds]}
        report[name] = {"queries":len(items),"v22_hits":int(before.sum()),"trials":trials}
        print(name, int(before.sum()), sorted(trials.items(),key=lambda t:(-t[1]["hits"],t[1]["lost"]))[:4],flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-test",action="store_true")
    mode.add_argument("--export-test-features",action="store_true")
    parser.add_argument("--fit-references", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    items,gold,fit = validation_inputs(V04/"valid_features.npz",DATA/"train_gold.json")
    with np.load(V04/"valid_features.npz") as saved:
        ids,qids = saved["item_ids"],saved["query_ids"]
        if not args.export_test_features:
            retrieval = saved["X"].reshape(*items.shape,-1)
    catalog = records(DATA/"catalog.json")
    labeled = records(DATA/"train_gold.json")
    by_query = {row["query_id"]:row for row in labeled}
    by_id = {row["item_id"]:row for row in labeled}
    assert ids.tolist()==[row["item_id"] for row in catalog]
    query = metadata([by_query[qid] for qid in qids])
    train_meta = metadata([by_id[ids[i]] for i in fit])
    cache = OUT/"validation_features.npz"
    _,store = np.unique([words(row["store"]).casefold().strip() for row in catalog],return_inverse=True)
    blank = np.array([not words(row["store"]).strip() for row in catalog])
    store[blank] = -1
    vectors_path = OUT/"catalog_vectors.npz"
    if vectors_path.exists():
        with np.load(vectors_path) as saved:
            if not np.array_equal(ids,saved["ids"]):
                raise ValueError("Catalog vector order changed")
            embedding = saved["vectors"]
    else:
        *_,title,detail,description = prepare_catalog(catalog,Path("outputs/v07/catalog_views_pretrained.pt"))
        embedding = normalize(.65*title+.30*detail+.05*description)
        np.savez_compressed(vectors_path,ids=ids,vectors=embedding)
    if args.export_test or args.export_test_features or not cache.exists():
        matrix = catalog_vectors(catalog)
    if not cache.exists():
        center,_ = timeline(matrix,fit,train_meta[:,:,0])
        shape = profiles(embedding,store,fit,train_meta)
        setup = np.concatenate((ridge_features(query[:,:,0],center[items]),history_features(items,query,shape)),axis=2)
        np.savez_compressed(cache,items=items,gold=gold,features=setup)
    if args.export_test or args.export_test_features:
        item_at = {item:i for i,item in enumerate(ids)}
        reference = [by_id[ids[i]] for i in fit] if args.fit_references else labeled
        indexed = np.array([item_at[row["item_id"]] for row in reference])
        ref = metadata(reference)
        center,_ = timeline(matrix,indexed,ref[:,:,0])
        shape = profiles(embedding,store,indexed,ref)
        with np.load(JOINT_OUT/"test_scores.npz") as saved:
            test_items,test_qids = saved["items"],saved["qids"]
        q = records(DATA/"test_queries.json")
        if test_qids.tolist() != [row["query_id"] for row in q]:
            raise ValueError("Test reviews are out of order")
        values = metadata(q)
        if args.export_test_features:
            history = np.concatenate((ridge_features(values[:,:,0],center[test_items]),
                                      history_features(test_items,values,shape)),axis=2)
            np.savez_compressed(OUT/"test_features.npz",items=test_items,qids=test_qids,features=history)
            print("Saved catalog history features for",len(history),"test queries",flush=True)
            return
    with np.load(cache) as saved:
        if not np.array_equal(items,saved["items"]) or not np.array_equal(gold,saved["gold"]):
            raise ValueError("History validation cache has different inputs")
        x = np.concatenate((retrieval,saved["features"]),axis=2)
    fit_mask = ~np.isin(items,fit)
    truth = items==gold[:,None]
    if args.export_test:
        model = fit_model(x[fit_mask],truth[fit_mask])
        with np.load(V04/"test_features.npz") as saved:
            if (not np.array_equal(saved["items"],test_items.ravel())
                    or not np.array_equal(saved["query_ids"],test_qids)):
                raise ValueError("Test catalog history and retrieval features disagree")
            base = saved["X"].reshape(*test_items.shape,-1)
        result = np.empty(test_items.shape,dtype=np.float32)
        for start in range(0,len(test_items),384):
            s = slice(start,start+384)
            block = np.concatenate((base[s],ridge_features(values[s,:,0],center[test_items[s]]),
                                    history_features(test_items[s],values[s],shape)),axis=2)
            result[s] = model.booster_.predict(block.reshape(-1,block.shape[-1]),raw_score=True).reshape(block.shape[:2])
        np.savez_compressed(OUT/"test_scores.npz",items=test_items,qids=test_qids,scores=result)
        print("Saved catalog histories for",len(result),"test queries",flush=True)
        return
    folds = list(GroupKFold(4).split(gold,groups=gold))
    scores = np.empty(items.shape,dtype=np.float32)
    for trained,held in folds:
        take = fit_mask[trained]
        model = fit_model(x[trained][take],truth[trained][take])
        scores[held] = model.booster_.predict(x[held].reshape(-1,x.shape[-1]),raw_score=True).reshape(len(held),-1)
    with np.load(V22/"oof_catalog_timeline.npz") as saved:
        if not np.array_equal(saved["items"],items):
            raise ValueError("v22 timeline order differs from the history candidates")
        timeline_score = saved["scores"]
    np.savez_compressed(OUT/"oof_scores.npz",items=items,gold=gold,scores=scores)
    validate(items,gold,scores,timeline_score,folds)


if __name__=="__main__":
    main()
