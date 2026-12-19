"""v217. Learn how five independent SPLADE votes distinguish hard products."""
import json
import time
import subprocess
import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from memory_views import OUT,encoding
from slate_coverage import HEADS,SOURCE
from sparse_memory_search import WIDE
from semantic_all_slots import score
from retrieval_audit import describe,ranks_of,update_experiments
from expanded_candidate_union import append_errors
from prepare_long_cross import save_npz


def evidence(query,docs,rows,items):
    result=[]
    batch=max(192,4096//items.shape[1])
    for i in range(0,len(rows),batch):
        sl=slice(i,i+batch)
        sub=items[sl]
        q=np.repeat(rows[sl],sub.shape[1])
        d=docs[sub.ravel()]
        denom=np.sqrt(np.asarray(d.multiply(d).sum(1)).ravel()).clip(min=.01)
        values=[]
        maximum=query[5*q]
        for j in range(5):
            x=query[5*q+j]
            if j:
                maximum=maximum.maximum(x)
            match=x.multiply(d)
            qnorm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel()).clip(min=.01)
            dot=np.asarray(match.sum(1)).ravel()
            values.append(np.stack([dot,dot/(qnorm*denom),np.diff(match.indptr)],1))
        cross=maximum.multiply(d)
        norm=np.sqrt(np.asarray(maximum.multiply(maximum).sum(1)).ravel()).clip(min=.01)
        raw=np.asarray(cross.sum(1)).ravel()
        r=np.sort(np.stack(values,1),axis=1)
        block=np.column_stack((raw,raw/(norm*denom),np.diff(cross.indptr),denom,r.reshape(len(q),-1),
                               r.mean(1),r.std(1),r[:,:,0].sum(1)/(raw+.01)))
        result.append(block.reshape(*sub.shape,-1))
    return np.concatenate(result).astype(np.float32)


def build():
    path=OUT/"admission.npz"
    if path.exists():
        return
    with (np.load(OUT/"layout.npz") as z,np.load(WIDE/"plan.npz") as w,
          np.load(OUT.parent/"v212_disagreement/features.npz") as f,
          np.load(OUT.parent/"v209_oof_rivals/mined.npz") as fit,
          np.load(OUT/"retrieval.npz") as r):
        ids=z["ids"]
        inv=np.full(50000,-1,int)
        inv[ids]=np.arange(len(ids))
        rows=inv[fit["target"]]
        assert ((rows>=0)&(rows<15200)).all() and np.array_equal(w["qids"],r["qids"])
        # No held label enters the composition of these slates.
        extra=np.column_stack((w["main_anchor"],w["alternate_anchor"],r["splade"][:,:10]))
        x,d=encoding("splade"),encoding("splade","catalog")
        train=evidence(x,d,rows,f["fit"])
        test=evidence(x,d,np.arange(16000,20000),extra)
        save_npz(path,train=train,test=test,items=extra,y=f["fit"]==fit["target"][:,None],qids=w["qids"])


def run():
    build()
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    stats,pred,errors=[],{},[]
    with (np.load(OUT/"admission.npz") as data,np.load(WIDE/"plan.npz") as w,
          np.load(OUT/"retrieval.npz") as r,np.load(SOURCE/"plan.npz") as p,
          np.load(OUT.parent/HEADS[0]/"predictions.npz") as a,
          np.load(OUT.parent/HEADS[1]/"predictions.npz") as b):
        qids,gold=w["qids"],w["gold"]
        assert all(np.array_equal(qids,z["qids"]) for z in (data,r,p,a,b))
        x,y=data["train"],data["y"]
        start=time.perf_counter()
        model=lgb.LGBMClassifier(n_jobs=4,n_estimators=110,learning_rate=.06,num_leaves=15,
                                 min_child_samples=90,reg_lambda=6,verbosity=-1,random_state=304217)
        model.fit(x.reshape(-1,x.shape[2]),y.ravel())
        duration=time.perf_counter()-start
        model.booster_.save_model(str(OUT/"admission.txt"))
        start=time.perf_counter()
        x=data["test"]
        logits=model.booster_.predict(x.reshape(-1,x.shape[2]),raw_score=True,num_threads=4).reshape(x.shape[:2])
        for i,v in enumerate(("main","alternate")):
            anchor=w[v+"_anchor"]
            old=ranks_of(anchor,gold)
            tail=anchor[:,5:]
            proposed=r["splade"][:,:10]
            assert np.array_equal(data["items"][:,i*10:(i+1)*10],anchor)
            assert np.array_equal(data["items"][:,20:],proposed)
            incoming=logits[:,20:]
            outgoing=logits[:,i*10+5:(i+1)*10]
            margin=incoming[:,:,None]-outgoing[:,None,:]
            valid=~(proposed[:,:,None]==anchor[:,None,:]).any(2)
            eligible=valid[:,:,None]&(tail==p["anchor"][i,:,5:])[:,None,:]
            priors=[]
            for z in (a,b):
                pool,probs=z[v+"_pool"],z[v+"_probability"]
                challenger=score(proposed,pool,probs)
                incumbent=score(tail,pool,probs)
                priors.append(np.log(challenger[:,:,None].clip(1e-12))-np.log(incumbent[:,None,:].clip(1e-12)))
                eligible &= incumbent[:,None,:]>0
            prior=np.mean(priors,axis=0)
            # Two routes: extremely strong text-only proposals and calibrated cross-supported evidence.
            new=eligible&(incoming[:,:,None]>0)&(margin>np.log(5))
            corroborated=eligible&(margin>np.log(2))&((margin+prior)>2*np.log(2))
            for tag,ok,merit in (("independent",new,margin),("joint",corroborated,margin+prior),
                                  ("guard",corroborated & (np.min(priors,axis=0)>0),margin+prior)):
                key="v217_"+tag
                zscore=np.where(ok,merit,-np.inf).reshape(len(gold),-1)
                ix=np.flatnonzero(ok.any((1,2)))
                add,drop=np.divmod(zscore[ix].argmax(1),5)
                final=anchor.copy()
                final[ix,drop+5]=proposed[ix,add]
                assert np.array_equal(final[:,:5],anchor[:,:5]) and (np.diff(np.sort(final,axis=1),axis=1)>0).all()
                after=ranks_of(final,gold)
                possible=(old<=10)|(proposed==gold[:,None]).any(1)
                row=describe(key,after,10,old,v,"historical_paired","splade_admission.py",
                             time.perf_counter()-start,candidate_hit=possible)
                row.update(git_commit=rev,baseline_version="v197",baseline_r10=float((old<=10).mean()),
                           train_seconds=duration,validation_queries=len(gold),qwen_allowed=False,
                           recovered_cohort=int(((after<=10)&r[v+"_cohort"]).sum()),changed_queries=len(ix))
                print(key,v,row["r10"],row["new_hits"],row["lost_hits"],len(ix),row["recovered_cohort"],flush=True)
                pred[v+"_"+key]=final
                stats.append(row)
                errors.append((key,v,qids,old,after))
    save_npz(OUT/"admission_predictions.npz",qids=qids,logits=logits,**pred)
    (OUT/"admission_metrics.json").write_text(json.dumps(stats,indent=2)+"\n")
    update_experiments(stats)
    append_errors(errors)


if __name__=="__main__":
    with threadpool_limits(4):
        run()
