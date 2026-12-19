"""v240. Compare every replaceable incumbent with a broader cold pool in one choice model."""
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from three_way_posterior import gather,VIEWS,HEADS
from three_way_protected import cold
from retrieval_audit import update_experiments,describe,ranks_of
from expanded_candidate_union import append_errors

OUT=Path("outputs/v240_cold_capacity")
ROOT=OUT.parent
BASE=ROOT/"v235_cold_expansion"
WIDE=ROOT/"v200_wide_titles"
SIZE=48


def fetch(items,pool,score):
    return np.vstack([gather(items[i:i+128],pool[i:i+128],score[i:i+128]) for i in range(0,len(items),128)])


def design(anchor,original,known,pool,one,two,oldpool,old,land,term,routes,indexed=False):
    joint=.5*(np.log(one.clip(1e-20))+np.log(two.clip(1e-20)))
    ok=(pool>=0)&(known[pool]==indexed)&(one>0)&(two>0)
    merit=joint+land+.5*np.where(np.isfinite(term),term,0.)
    order=np.argsort(-np.where(ok,merit,-np.inf),axis=1,kind="stable")
    pure=np.argsort(-np.where(ok,joint,-np.inf),axis=1,kind="stable")
    offers=[]
    for i,z in enumerate(anchor):
        choices=np.stack([order[i],pure[i]],axis=1).ravel()
        already=set(z)
        take=[]
        for j in choices:
            if ok[i,j] and pool[i,j] not in already:
                already.add(pool[i,j])
                take.append(pool[i,j])
                if len(take)==SIZE:
                    break
        offers.append(take+[-1]*(SIZE-len(take)))
    items=np.hstack([anchor[:,5:],np.array(offers)])
    a,b,l,t=[fetch(items,pool,x) for x in (one,two,land,term)]
    valid=(items>=0)&(a>0)&(b>0)
    status=known[items]!=indexed
    h=fetch(items,oldpool,old)
    def lp(x):
        return np.log(np.nan_to_num(x).clip(1e-6,1.))
    pos=np.broadcast_to(np.arange(items.shape[1]),items.shape)
    features=[(lp(a)+lp(b))*.5,abs(lp(a)-lp(b)),lp(h),np.isfinite(h),np.nan_to_num(l),
              np.where(np.isfinite(t),t,0.),np.isfinite(t),pos<5,np.maximum(4-pos,0)]
    for r in routes:
        rank=fetch(items,r,np.broadcast_to(np.arange(r.shape[1]),r.shape))
        features.extend([-np.log1p(np.nan_to_num(rank,nan=r.shape[1])),np.isfinite(rank)])
    protect=(anchor[:,5:]!=original[:,5:])|status[:,:5]|~valid[:,:5]
    return dict(x=np.stack(features,2).astype(float),items=items,valid=valid,known=status,
                anchor=anchor,protect=protect)


def build():
    OUT.mkdir(exist_ok=True)
    with np.load(BASE/"predictions.npz") as base,np.load(WIDE/"plan.npz") as w, \
         np.load(ROOT/HEADS[0]/"predictions.npz") as left,np.load(ROOT/HEADS[1]/"predictions.npz") as right, \
         np.load(ROOT/"v103_cross_swap/swap_predictions.npz") as prior, \
         np.load(ROOT/"v124_paired_landmark/evidence.npz") as l,np.load(ROOT/"v125_term_identity/scores.npz") as t, \
         np.load(ROOT/"v238_contrastive_e5/search.npz") as e,np.load(ROOT/"v237_colbert_recall/search.npz") as m, \
         np.load(ROOT/"v231_three_evidence/predictions.npz") as tri, \
         np.load(ROOT/"v230_three_way/union.npz") as r,np.load(BASE/"conditional.npz") as f:
        ids,gold=w["qids"],w["gold"]
        assert all(np.array_equal(ids,z["qids"]) for z in (left,right,l,t,base,prior,m,tri,f))
        cases=[]
        for v in VIEWS:
            path=OUT/(v+".npz")
            if not path.exists():
                pool=left[v+"_pool"]
                assert all(np.array_equal(pool,z[v+"_pool"]) for z in (right,l,t))
                c=design(base[v+"_v235_expanded"],w[v+"_anchor"],w[v+"_known"],pool,
                         left[v+"_probability"],right[v+"_probability"],prior["pool"],prior[v+"_probability"],
                         l[v],t[v],[tri["blind"],r["rank"][16000:],e["adapted"][800:],m["rank"][:,:300]])
                np.savez(path,qids=ids,**c)
            with np.load(path) as z:
                c=dict(z)
                assert np.array_equal(c["qids"],ids) and np.array_equal(c["anchor"],base[v+"_v235_expanded"])
                c["match"]=c["items"]==gold[:,None]
                cases.append(c)
        return ids,gold,cases,f["fold"]


def choose(c,score,limit,margin):
    ok=c["valid"]&~c["known"]
    result=c["anchor"].copy()
    put=np.argsort(-np.where(ok[:,5:],score[:,5:],-np.inf),axis=1,kind="stable")+5
    drop=np.argsort(np.where(c["protect"],np.inf,score[:,:5]),axis=1,kind="stable")
    rows=np.arange(len(put))
    for k in range(limit):
        a,b=put[:,k],drop[:,k]
        ix=np.flatnonzero(ok[rows,a]&~c["protect"][rows,b]&(score[rows,a]-score[rows,b]>margin))
        result[ix,5+b[ix]]=c["items"][ix,a[ix]]
    return result


def logs(folder,results,ids,gold,fold,command,fit,elapsed,gpu=None,control=None,baseline="v235_expanded"):
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    rows,errors,cache=[],[],{}
    for name,v,a,b,possible in results:
        assert (np.diff(np.sort(b,axis=1),axis=1)>0).all() and np.array_equal(a[:,:5],b[:,:5])
        before,after=ranks_of(a,gold),ranks_of(b,gold)
        assert not ((after<=10)&~possible).any()
        delta=(after<=10).astype(int)-(before<=10).astype(int)
        row=describe(name,after,10,before,v,"historical_paired_meta_oof",command,elapsed,candidate_hit=possible)
        nets=np.bincount(fold,weights=delta).astype(int).tolist()
        row.update(baseline_version=baseline,baseline_r10=float((before<=10).mean()),git_commit=rev,
                   changed_queries=int((b!=a).any(1).sum()),validation_queries=len(gold),qwen_allowed=False,
                   train_seconds=fit,inference_seconds=elapsed,gpu_peak_mib=gpu,fold_nets=nets)
        if control is not None:
            ref=(control[v]==gold[:,None]).any(1)
            row.update(v241_new=int(((after<=10)&~ref).sum()),v241_lost=int(((after>10)&ref).sum()))
            print("versus v241",v,row["v241_new"],row["v241_lost"],flush=True)
        rows.append(row)
        errors.append((name,v,ids,before,after))
        cache[v+"_"+name]=b
        print(name,v,row["r10"],row["new_hits"],row["lost_hits"],nets,row["changed_queries"],flush=True)
    np.savez_compressed(folder/"predictions.npz",qids=ids,**cache)
    (folder/"metrics.json").write_text(json.dumps(rows,indent=2))
    update_experiments(rows)
    append_errors(errors)


def run():
    ids,gold,cases,fold=build()
    t=time.perf_counter()
    scores,weights=cold(cases,gold,fold)
    fit=time.perf_counter()-t
    np.savez(OUT/"conditional.npz",scores=scores,weights=weights,fold=fold,qids=ids)
    results=[]
    t=time.perf_counter()
    for v,c,z in zip(VIEWS,cases,scores):
        a=c["anchor"]
        possible=(a==gold[:,None]).any(1)|((c["match"][:,5:]&c["valid"][:,5:]).any(1)&(~c["protect"]).any(1))
        for name,k,margin in (("single",1,np.log(2)),("multi",3,np.log(2)),("unrestricted",3,0.)):
            results.append(("v240_"+name,v,a,choose(c,z,k,margin),possible))
    logs(OUT,results,ids,gold,fold,"cold_capacity.py",fit,time.perf_counter()-t)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
