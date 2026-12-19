"""Learn whether review metadata warrants changing v21's candidate allocation."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_ranker import validation_inputs
from calibrated_recovery import COLD_OUT, DATA, JOINT_OUT, SUBMISSION as V18_CSV, V04, calibrate
from calibrated_recovery import indexed_rate, recover, warm_strength
from catalog_timeline import refine as refine_timeline
from check_submission import check
from cold_ranking import normalized
from main import records, submit
from memory_expansion import OUT as MEMORY_OUT, fit_model, swap
from review_metadata_ranker import OUT as V21, SUBMISSION as V21_CSV, align_scores
from review_metadata_ranker import metadata, metadata_features, select, validation
from slot_allocation import load_inputs, predict_rows, prepare
from v04_rival_fusion import read_anchors


OUT = Path("outputs/v22_metadata_allocation")
SUBMISSION = Path("submission/v22_metadata_allocation/2024320335_final.csv")


def attach_metadata(x, items, known, pool, ends, extra):
    """Attach metadata and compare dates against other indexed products for each query."""
    indexed = known[items]
    context = np.full((*items.shape, extra.shape[1]), np.nan, dtype=np.float32)
    for i, (first, last) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        positions = np.flatnonzero(indexed[i])
        candidates = pool[first:last]
        indices = np.searchsorted(candidates, items[i, positions])
        if not np.array_equal(candidates[indices], items[i, positions]):
            raise ValueError("Missing metadata reference")
        context[i, positions] = extra[first+indices]
    compare = context[:,:,[0,1,2,3,4,7,8,9,10,11,12,14,16,18]]
    valid = np.isfinite(compare)
    n = valid.sum(1,keepdims=True).clip(min=1)
    mean = np.where(valid, compare, 0.).sum(1,keepdims=True)/n
    delta = np.where(valid, compare-mean, np.nan)
    return np.concatenate((x,context,delta), axis=2, dtype=np.float32)


def prior_scores(items, joint, prior, specialist, known):
    eligible = ~known[items]
    ordinal = .65*normalized(items,prior,eligible)+.35*specialist
    return .5*joint + .5*calibrate(items,joint,ordinal,eligible)


def classify_slots(items, anchor, known, initial, metadata, joint, weight, margin, limit, policy):
    """Allow a slot change only when the advantaged group has adequate evidence."""
    result = anchor.copy()
    membership = items[:,:,None] == anchor[:,None,:]
    if not membership.any(1).all():
        raise ValueError("The anchor contains products outside the shared shortlist")
    indexed = known[items]
    inside = membership.any(2)
    base = np.where(indexed, .55*metadata+.45*initial, initial)
    score = (1-weight)*base+weight*joint
    row = np.arange(len(items))
    added, removed = np.zeros_like(inside), np.zeros_like(inside)
    for _ in range(limit):
        options = []
        for promote_indexed in (True, False):
            if policy == "indexed" and not promote_indexed:
                continue
            incoming = ~inside & ~added & (indexed == promote_indexed)
            outgoing = inside & ~removed & (indexed != promote_indexed)
            add = np.where(incoming,score,-np.inf).argmax(1)
            drop = np.where(outgoing,score,np.inf).argmin(1)
            permitted = incoming[row,add] & outgoing[row,drop]
            if promote_indexed:
                permitted &= metadata[row,add] > .015
            else:
                permitted &= metadata[row,drop] < .025
            surplus = score[row,add]-score[row,drop]
            options.append((add, drop, np.where(permitted,surplus,-np.inf)))
        best = np.argmax(np.stack([o[2] for o in options]),axis=0)
        add, drop, surplus = (np.stack([o[j] for o in options])[best,row] for j in range(3))
        use = row[surplus > margin]
        slot = membership[use,drop[use]].argmax(1)
        result[use,slot] = items[use,add[use]]
        removed[use,drop[use]] = True
        added[use,add[use]] = True
    return result


def admit_extra(items, anchor, known, pool, ends, probabilities):
    """Admit at most one indexed candidate from the wider review pool."""
    result = anchor.copy()
    for i, (first,last) in enumerate(zip(ends[:-1],ends[1:],strict=True)):
        slots = np.flatnonzero(known[anchor[i]])
        if not len(slots):
            continue
        candidates = pool[first:last]
        scores = probabilities[first:last]
        eligible = ~np.isin(candidates,items[i]) & ~np.isin(candidates,anchor[i])
        if not eligible.any():
            continue
        current = np.searchsorted(candidates,anchor[i,slots])
        if not np.array_equal(candidates[current],anchor[i,slots]):
            raise ValueError("The indexed anchor is missing from the review pool")
        weakest = scores[current].argmin()
        best = np.where(eligible,scores,-np.inf).argmax()
        if scores[best] > max(.015,scores[current[weakest]]+.01):
            result[i,slots[weakest]] = candidates[best]
    return result


def alternate(items, gold, ids, primary_known, fit, qids):
    labeled = records(DATA/"train_gold.json")
    by_id = {row["item_id"]:row for row in labeled}
    by_query = {row["query_id"]:row for row in labeled}
    indexed = np.r_[fit, gold[~primary_known[gold]]]
    with np.load(V21/"alternate_review_features.npz") as saved:
        if not np.array_equal(saved["items"],items) or not np.array_equal(saved["indexed"],indexed):
            raise ValueError("Alternate index does not match validation queries")
        pool, memory, ends, initial, known = (saved[k] for k in ("pool","x","ends","anchor","known"))
    extra = metadata_features(metadata([by_query[k] for k in qids])[:,[0,4]],
        metadata([by_id[ids[i]] for i in indexed])[:,1:4], indexed, pool, ends,len(ids))
    return pool,memory,ends,initial,known,extra


def train_validation(data):
    items,gold,ids,known,anchor,old,pool,memory,ends,target,extra,folds = data
    with np.load(V04/"valid_features.npz") as saved:
        qids = saved["query_ids"]
    _,_,fit = validation_inputs(V04/"valid_features.npz", DATA/"train_gold.json")
    original, rival_attributes = load_inputs("valid",items,qids)
    v04 = np.load(V04/"oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rivals = np.load("outputs/v08/oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    base = .7*v04+.3*rivals
    with np.load(MEMORY_OUT/"validation_features.npz") as saved:
        pre_anchor = saved["anchor"]
    with np.load(COLD_OUT/"oof_scores.npz") as saved:
        catalog_prior,specialist = saved["base"],saved["mixed_signal"]
    with np.load(JOINT_OUT/"oof_anchor.npz") as saved:
        old_joint = saved["scores"]
    apool,amemory,aends,ainitial,aknown,aextra = alternate(items,gold,ids,known,fit,qids)
    primary = prepare(items,base,original,rival_attributes,pool,memory,ends,pre_anchor,known)
    auxiliary = prepare(items,base,original,rival_attributes,apool,amemory,aends,ainitial,aknown)
    joint = attach_metadata(primary,items,known,pool,ends,extra)
    alt_joint = attach_metadata(auxiliary,items,aknown,apool,aends,aextra)
    truth = items == gold[:,None]
    row = np.repeat(np.arange(len(gold)),np.diff(ends))
    alt_row = np.repeat(np.arange(len(gold)),np.diff(aends))
    f = np.column_stack((memory,extra))
    af = np.column_stack((amemory,aextra))
    pm,am,ref = np.empty(len(pool)),np.empty(len(apool)),np.empty(len(apool))
    primary_joint,alt_updated,alt_old = np.empty_like(base),np.empty_like(base),np.empty_like(base)
    for fold,(train,held) in enumerate(folds,1):
        train_pool,held_pool,alt_pool = np.isin(row,train),np.isin(row,held),np.isin(alt_row,held)
        metadata_model = fit_model(f[train_pool],target[train_pool])
        pm[held_pool],am[alt_pool] = metadata_model.booster_.predict(f[held_pool]),metadata_model.booster_.predict(af[alt_pool])
        ref[alt_pool] = fit_model(memory[train_pool],target[train_pool]).booster_.predict(amemory[alt_pool])
        m = fit_model(primary[train].reshape(-1,primary.shape[-1]),truth[train].ravel())
        alt_old[held] = predict_rows(m,auxiliary[held])
        m = fit_model(joint[train].reshape(-1,joint.shape[-1]),truth[train].ravel())
        primary_joint[held],alt_updated[held] = predict_rows(m,joint[held]),predict_rows(m,alt_joint[held])
        print(f"Completed allocation fold {fold}/4",flush=True)
    for i,(first,last) in enumerate(zip(aends[:-1],aends[1:],strict=True)):
        score = ref[first:last]
        score[~np.isin(apool[first:last],items[i])] = -np.inf
    v15 = swap(apool,aends,ainitial,aknown,ref,.025,compare_all=True)
    aanchor = ainitial.copy()
    reference = warm_strength(items,old_joint,known)
    warm = warm_strength(items,alt_old,aknown)
    for train,held in folds:
        rate = indexed_rate(reference[train],warm[held],known[gold[train]])
        aanchor[held] = recover(items[held],v15[held],aknown,alt_old[held],catalog_prior[held],
                                specialist[held],rate)[0]
    alt_prior = prior_scores(items,alt_old,catalog_prior,specialist,aknown)
    cases = []
    for k,a,p,po,e,local,j in (
            (known,anchor,old,pool,ends,pm,primary_joint),
            (aknown,aanchor,alt_prior,apool,aends,am,alt_updated)):
        aligned = align_scores(items,k,po,e,local)
        v21 = select(items,a,aligned,p,k,1.,.005,2)
        cases.append((k,v21,p,aligned,j))
    np.savez_compressed(OUT/"oof_scores.npz", items=items, gold=gold,
        main_known=cases[0][0], main_anchor=cases[0][1], main_prior=cases[0][2],
        main_local=cases[0][3], main_joint=cases[0][4], main_pool=pool, main_ends=ends, main_memory=pm,
        alternate_known=cases[1][0], alternate_anchor=cases[1][1], alternate_prior=cases[1][2],
        alternate_local=cases[1][3], alternate_joint=cases[1][4], alternate_pool=apool,
        alternate_ends=aends, alternate_memory=am)
    return cases


def measure(items,gold,folds,cases):
    out = {}
    for name,(known,anchor,prior,warm,joint) in zip(("main","alternate"),cases,strict=True):
        before = (anchor == gold[:,None]).any(1)
        indexed = known[gold]
        trial = {}
        for weight in (.5,.75,1.):
            for margin in (.008,.02,.04):
                for limit,policy in ((1,"indexed"),(1,"both"),(2,"both")):
                    proposed = classify_slots(items,anchor,known,prior,warm,joint,weight,margin,limit,policy)
                    hit = (proposed == gold[:,None]).any(1)
                    results = {"hits":int(hit.sum()),"gained":int((hit&~before).sum()),
                        "lost":int((before&~hit).sum()),
                        "indexed_delta":int(hit[indexed].sum()-before[indexed].sum()),
                        "unindexed_delta":int(hit[~indexed].sum()-before[~indexed].sum()),
                        "folds":[int(hit[t].sum()-before[t].sum()) for _,t in folds],
                        "changed":int((proposed!=anchor).any(1).sum())}
                    trial[f"{weight}/{margin}/{limit}/{policy}"] = results
        out[name] = {"queries":len(gold),"v21_hits":int(before.sum()),
                     "indexed_hits":int((before&indexed).sum()),"trials":trial}
        print(name,out[name]["v21_hits"],sorted(trial.items(),key=lambda r:(-r[1]["hits"],r[1]["lost"]))[:5],flush=True)
    (OUT/"metrics.json").write_text(json.dumps(out,indent=2),encoding="utf8")


def evaluate_policy(items, gold, folds, args):
    with np.load(OUT/"oof_scores.npz") as cached, np.load(OUT/"oof_catalog_timeline.npz") as dates:
        if not np.array_equal(cached["items"],items) or not np.array_equal(dates["items"],items):
            raise ValueError("Timeline and allocation checkpoints disagree")
        timeline = dates["scores"]
        cases = [tuple(cached[name+"_"+key] for key in ("known","anchor","prior","local","joint","pool","ends","memory"))
                 for name in ("main","alternate")]
    report = {}
    for name,(known,anchor,prior,warm,joint,pool,ends,memory) in zip(("main","alternate"),cases,strict=True):
        before = (anchor == gold[:,None]).any(1)
        began = anchor
        if not args.skip_allocation:
            began = classify_slots(items,anchor,known,prior,warm,joint,
                                   args.weight,args.margin,args.limit,args.policy)
        by_timeline = refine_timeline(items,known,began,timeline,np.log(prior.clip(1e-7)),
                                      args.timeline_weight,args.timeline_margin)
        indexed = known[gold]
        report[name] = {"queries":len(gold), "v21_hits":int(before.sum())}
        stages = [("allocation",began),("combined",by_timeline)]
        if args.include_extra:
            stages.append(("with_extra",admit_extra(items,by_timeline,known,pool,ends,memory)))
        for stage,ranked in stages:
            hit = (ranked == gold[:,None]).any(1)
            report[name][stage] = {
                "hits":int(hit.sum()),"gained":int((hit&~before).sum()),"lost":int((before&~hit).sum()),
                "indexed_delta":int(hit[indexed].sum()-before[indexed].sum()),
                "unindexed_delta":int(hit[~indexed].sum()-before[~indexed].sum()),
                "folds":[int(hit[t].sum()-before[t].sum()) for _,t in folds],
            }
    (OUT/"combined_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)


def final_models(data):
    items,gold,_,known,_,_,pool,memory,ends,target,extra,_ = data
    with np.load(V04/"valid_features.npz") as saved:
        qids = saved["query_ids"]
    with np.load(MEMORY_OUT/"validation_features.npz") as saved:
        initial = saved["anchor"]
    original,rival = load_inputs("valid",items,qids)
    v04 = np.load(V04/"oof_rank_scores_ensemble_relative.npy").reshape(items.shape)
    rivals = np.load("outputs/v08/oof_rank_scores_ensemble_relative_rivals.npy").reshape(items.shape)
    raw = prepare(items,.7*v04+.3*rivals,original,rival,pool,memory,ends,initial,known)
    x = attach_metadata(raw,items,known,pool,ends,extra)
    model = fit_model(x.reshape(-1,x.shape[-1]),(items==gold[:,None]).ravel())
    indexed = fit_model(np.column_stack((memory,extra)),target)
    return model,indexed


def predict(data,args):
    ids = data[2]
    with np.load(JOINT_OUT/"test_scores.npz") as saved, np.load(COLD_OUT/"test_specialist_scores.npz") as cold:
        items,qids,old = saved["items"],saved["qids"],saved["scores"]
        if not np.array_equal(items,cold["items"]) or not np.array_equal(qids,cold["qids"]):
            raise ValueError("Test shortlist does not match v18 scores")
        known,catalog_prior,specialist = cold["known"],cold["catalog_prior"],cold["learned"]
    prior = prior_scores(items,old,catalog_prior,specialist,known)
    anchor = read_anchors(V21_CSV,qids,ids)
    draft = anchor
    if not args.skip_allocation:
        model,metadata_model = final_models(data)
        original,rival = load_inputs("test",items,qids)
        with np.load(JOINT_OUT/"test_review_evidence.npz") as cached:
            if not np.array_equal(items,cached["items"]) or not np.array_equal(qids,cached["qids"]):
                raise ValueError("Test reference evidence does not match candidate order")
            pool,memory,ends = cached["pool"],cached["memory"],cached["ends"]
        from v04_rival_fusion import load_test_scores
        candidate_ids, score_queries, score_products, v04, rivals = load_test_scores(Path("outputs/v08"))
        if (not np.array_equal(items,candidate_ids) or not np.array_equal(qids,score_queries)
                or not np.array_equal(ids,score_products)):
            raise ValueError("v04 scores do not match the v21 candidate order")
        base = .7*v04+.3*rivals
        v11 = read_anchors(Path("submission/v11_review_memory/2024320335_final.csv"),qids,ids)
        q = records(DATA/"test_queries.json")
        if qids.tolist() != [row["query_id"] for row in q]:
            raise ValueError("Test queries do not match the features")
        by_id = {row["item_id"]:row for row in records(DATA/"train_gold.json")}
        indexed = np.flatnonzero(known)
        query,references = metadata(q),metadata([by_id[ids[i]] for i in indexed])
        updated = np.zeros_like(base)
        memory_prob = np.zeros(len(pool),dtype=np.float64)
        for first in range(0,len(items),512):
            last = min(first+512,len(items))
            section = slice(first,last)
            a,b = ends[first],ends[last]
            batch_ends = ends[first:last+1]-a
            raw = prepare(items[section],base[section],original[section],rival[section],
                          pool[a:b],memory[a:b],batch_ends,v11[section],known)
            for offset in range(5):
                q_view = query[section][:,(offset+np.arange(2))%5]
                r_view = references[:,(offset+np.arange(3))%5]
                extra = metadata_features(q_view,r_view,indexed,pool[a:b],batch_ends,len(ids))
                matrix = attach_metadata(raw,items[section],known,pool[a:b],batch_ends,extra)
                updated[section] += predict_rows(model,matrix)/5
                memory_prob[a:b] += metadata_model.booster_.predict(np.column_stack((memory[a:b],extra)))/5
            if first and first%4096 == 0:
                print(f"Scored {first:,}/{len(items):,} queries",flush=True)
        aligned = align_scores(items,known,pool,ends,memory_prob)
        v18 = read_anchors(V18_CSV,qids,ids)
        reproduced = select(items,v18,aligned,prior,known,1.,.005,2)
        if not np.array_equal(reproduced,anchor):
            raise ValueError("Could not reproduce v21 before applying new allocations")
        if args.cache_test_joint:
            np.savez_compressed(OUT/"test_joint_scores.npz",items=items,qids=qids,known=known,scores=updated)
            print(f"Cached v22 allocation scores for {len(items):,} queries",flush=True)
            return
        draft = classify_slots(items,anchor,known,prior,aligned,updated,
                               args.weight,args.margin,args.limit,args.policy)
    with np.load(OUT/"test_catalog_timeline.npz") as dates:
        if not np.array_equal(dates["items"],items) or not np.array_equal(dates["qids"],qids):
            raise ValueError("The timeline scores use a different test shortlist")
        result = refine_timeline(items,known,draft,dates["scores"],np.log(prior.clip(1e-7)),
                                 args.timeline_weight,args.timeline_margin)
    if not np.array_equal(known[result],known[draft]):
        raise ValueError("The timeline changed the slot allocation")
    temporal_updates = int((result!=draft).any(1).sum())
    expanded = 0
    if args.include_extra:
        extended = admit_extra(items,result,known,pool,ends,memory_prob)
        expanded = int((extended!=result).any(1).sum())
        result = extended
    SUBMISSION.parent.mkdir(parents=True,exist_ok=True)
    submit(None,SUBMISSION,qids,ids[result])
    check(SUBMISSION,DATA)
    delta = known[result].sum(1)-known[anchor].sum(1)
    changes = {"queries":len(items),"changed":int((result!=anchor).any(1).sum()),
               "more_indexed_slots":int((delta>0).sum()),"fewer_indexed_slots":int((delta<0).sum()),
               "timeline_changes":temporal_updates,"expanded_review_candidates":expanded}
    (OUT/"prediction_changes.json").write_text(json.dumps(changes,indent=2),encoding="utf8")
    print(json.dumps(changes),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict", action="store_true")
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--cache-test-joint", action="store_true")
    parser.add_argument("--skip-allocation", action="store_true")
    parser.add_argument("--weight", type=float, default=1.)
    parser.add_argument("--margin", type=float, default=.008)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--policy", choices=("indexed","both"), default="both")
    parser.add_argument("--include-extra", action="store_true")
    parser.add_argument("--timeline-weight",type=float,default=.5)
    parser.add_argument("--timeline-margin",type=float,default=.03)
    args = parser.parse_args()
    if args.predict and args.include_extra and args.skip_allocation:
        parser.error("--include-extra requires the review-allocation scores")
    if args.cache_test_joint and args.skip_allocation:
        parser.error("Caching the joint scores requires the allocation model")
    OUT.mkdir(parents=True,exist_ok=True)
    data = validation()
    if args.predict or args.cache_test_joint:
        predict(data,args)
    elif args.compare:
        evaluate_policy(data[0],data[1],data[-1],args)
    else:
        measure(data[0],data[1],data[-1],train_validation(data))


if __name__ == "__main__":
    main()
