"""v233. Estimate how often a different product's train query rates a rival as highly."""
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from three_way_posterior import data,crossfit,VIEWS,OUT as POST
from three_way_retrieval import CACHE,MINE,E5,OUT as TRI,split
from evaluate_cross_rivals import record
from expanded_candidate_union import append_errors
from retrieval_audit import update_experiments

OUT=Path("outputs/v233_negative_memory")


def streams():
    with np.load(TRI/"tfidf_rank.npz") as a:
        yield a["rank"],a["values"]
    with np.load(MINE/"fit_pool.npz") as s,np.load(CACHE/"catalog.npz") as h:
        yield np.vstack([s["items"],h["rank"]]),np.vstack([s["scores"],h["score"]])
    with np.load(E5/"retrieval.npz") as e:
        yield e["joint"],e["joint_val"]


def count_above(bank,values,items,query):
    # Ordered product-score keys avoid a dense product-by-query comparison.
    # Use a common strictly increasing transformation on both sides.
    lo,hi=min(values.min(),query.min()),max(values.max(),query.max())
    def key(p,x):
        return p.astype(np.float64)+.5*(x.astype(np.float64)-lo)/(hi-lo)
    sorted_keys=np.sort(key(bank,values))
    ends=np.bincount(bank,minlength=50000).cumsum()
    result=ends[items]-np.searchsorted(sorted_keys,key(items,query),side="left")
    assert (result>=0).all()
    return result


def memory(cases,ids,train,official=None):
    # No benchmark targets, test queries, product identity or bank-membership indicators.
    items=np.hstack([c["items"] for c in cases])
    frequency=[]
    rarity=[]
    for channel,(rank,scores) in enumerate(streams()):
        assert rank.shape==scores.shape==(20000,300)
        assert np.isfinite(scores).all() and (np.diff(scores,axis=1)<=1e-5).all()
        keep=rank[train]!=ids[train,None]
        bank=rank[train][keep]
        value=scores[train][keep]
        pos=np.broadcast_to(np.arange(300),keep.shape)[keep]
        other,raw=(rank[16000:],scores[16000:]) if official is None else official[channel]
        index=items[:,:,None]==other[:,None,:]
        seen=index.any(2)
        location=index.argmax(2)
        current=np.take_along_axis(raw,location,axis=1)
        # Only compare within the cached top 300. Unobserved scores are explicitly censored.
        better=count_above(bank,value,items,current)
        ranked=count_above(bank,-pos,items,-location)
        total=np.bincount(bank,minlength=50000)[items]
        top=np.bincount(bank[pos<10],minlength=50000)[items]
        frequency.extend([np.log1p(total),np.log1p(top)])
        rarity.extend([seen,np.where(seen,np.log1p(better),0.),np.where(seen,np.log1p(ranked),0.)])
        print("negative pairs",len(bank),"coverage",round(seen.mean(),3),flush=True)
    # Two aggregates measure recurrence across independent channels.
    vals=np.stack(rarity,-1).reshape(*items.shape,3,3)
    observed=vals[:,:,:,0].sum(2).clip(min=1)
    means=vals[:,:,:,1:].sum(2)/observed[:,:,None]
    array=np.stack(frequency+rarity+[means[:,:,0],means[:,:,1]],2)
    return np.stack(np.split(array,len(cases),axis=1))


def run():
    OUT.mkdir(exist_ok=True)
    start=time.perf_counter()
    qids,gold,cases=data()
    ids,train,_=split()
    assert np.array_equal(ids[16000:],gold) and not np.intersect1d(ids[train],gold).size
    path=OUT/"memory.npz"
    if not path.exists():
        features=memory(cases,ids,train)
        np.savez(path,features=features,qids=qids,seconds=time.perf_counter()-start)
    with np.load(path) as z,np.load(POST/"posterior.npz") as prior:
        assert np.array_equal(qids,z["qids"]) and np.array_equal(prior["qids"],qids)
        for c,x in zip(cases,z["features"],strict=True):
            c["x"]=np.concatenate([c["x"],x],axis=-1)
        t=time.perf_counter()
        # First variant uses separate per-route recurrence. Second adds mean exposure.
        values,fold,weight,loss=crossfit(cases,gold)
        elapsed=time.perf_counter()-t
        assert np.array_equal(fold,prior["fold"])
        control=prior["logits"][:,:,:,1]
        print("v232 / v233 conditional NLL",prior["loss"][1],loss,flush=True)
    np.savez(OUT/"posterior.npz",logits=values,weights=weight,loss=loss,qids=qids,fold=fold)
    params=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                command="three_way_memory.py",start=start,train_seconds=elapsed,gpu_mib=None,inference_seconds=None)
    metrics,errors,pred=[],[],{}
    for i,c in enumerate(cases):
        v=VIEWS[i]
        valid=c["free"][:,None,None]&~c["protect"][:,None,:]&c["valid"][:,5:,None]
        eligible=c["free"]&c["match"][:,5:].any(1)&(~c["protect"]).any(1)
        gap=values[i,:,5:,None,1]-values[i,:,None,:5,1]
        previous=control[i,:,5:,None]-control[i,:,None,:5]
        for tag,merit in (("memory",gap),("stable",np.minimum(gap,previous))):
            rank=np.where(valid,merit,-np.inf).reshape(len(gold),-1)
            rows=np.flatnonzero(rank.max(1)>np.log(2.))
            add,remove=np.divmod(rank[rows].argmax(1),5)
            result=c["base"].copy()
            result[rows,remove+5]=c["items"][rows,add+5]
            name="v233_"+tag
            row,err=record(name,v,qids,gold,c["anchor"],c["base"],result,eligible,params)
            row.update(status="historical_grouped_meta_oof")
            metrics.append(row)
            errors.append(err)
            pred[v+"_"+name]=result
    np.savez_compressed(OUT/"predictions.npz",qids=qids,**pred)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    update_experiments(metrics)
    append_errors(errors)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
