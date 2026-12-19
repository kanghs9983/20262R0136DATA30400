"""v234. Keep reference-backed incumbents. Calibrate cold-to-cold edits separately."""
from pathlib import Path
import json
import subprocess
import time
import numpy as np
from threadpoolctl import threadpool_limits
from three_way_memory import OUT as MEMORY
from three_way_posterior import data,predict,VIEWS
from evaluate_cross_rivals import record
from expanded_candidate_union import append_errors
from retrieval_audit import update_experiments

OUT=Path("outputs/v234_protected")


def cold(cases,gold,fold):
    n=len(gold)
    x,valid,known,match=[np.concatenate([c[name] for c in cases]) for name in ("x","valid","known","match")]
    mask=valid&~known
    y=match&mask
    scores=np.full(mask.shape,np.nan)
    weights=[]
    for k in range(4):
        ev=np.flatnonzero(fold==k)
        tr=np.flatnonzero(fold!=k)
        assert not np.intersect1d(gold[tr],gold[ev]).size
        fit,held=np.r_[tr,tr+n],np.r_[ev,ev+n]
        scores[held],coef=predict(x,y,mask,fit,held)
        weights.append(coef)
    assert np.isfinite(scores).all()
    return scores.reshape(2,n,-1),np.stack(weights)


def run():
    OUT.mkdir(exist_ok=True)
    start=time.perf_counter()
    qids,gold,cases=data()
    path=OUT/"scores.npz"
    with np.load(MEMORY/"posterior.npz") as z,np.load(MEMORY/"memory.npz") as bank:
        assert np.array_equal(qids,z["qids"]) and np.array_equal(qids,bank["qids"])
        joint=z["logits"][...,1]
        fold=z["fold"]
        if not path.exists():
            for c,f in zip(cases,bank["features"],strict=True):
                c["x"]=np.concatenate([c["x"],f],-1)
            t=time.perf_counter()
            cold_scores,weights=cold(cases,gold,fold)
            np.savez(path,qids=qids,scores=cold_scores,weights=weights,fold=fold,seconds=time.perf_counter()-t)
    with np.load(path) as z:
        assert np.array_equal(qids,z["qids"]) and np.array_equal(fold,z["fold"])
        scores,seconds=z["scores"],float(z["seconds"])
    params=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                command="three_way_protected.py",start=start,gpu_mib=None,inference_seconds=None)
    metrics,errors,pred,audit=[],[],{},{}
    for i,c in enumerate(cases):
        view=VIEWS[i]
        frozen=c["protect"]|c["known"][:,:5]
        free=c["free"]&(~frozen).any(1)
        for tag,logit in (("protect",joint[i]),("cold",scores[i])):
            t=time.perf_counter()
            valid=c["valid"][:,5:].copy()
            if tag=="cold":
                valid &= ~c["known"][:,5:]
            eligible=((c["match"][:,5:]&valid).any(1))&free
            merit=logit[:,5:,None]-logit[:,None,:5]
            ok=free[:,None,None]&~frozen[:,None,:]&valid[:,:,None]
            rank=np.where(ok,merit,-np.inf).reshape(len(gold),-1)
            rows=np.flatnonzero(rank.max(1)>np.log(2.))
            add,remove=np.divmod(rank[rows].argmax(1),5)
            result=c["base"].copy()
            result[rows,5+remove]=c["items"][rows,add+5]
            assert not c["known"][rows,remove].any()
            name="v234_"+tag
            params.update(train_seconds=seconds if tag=="cold" else None,inference_seconds=time.perf_counter()-t)
            row,err=record(name,view,qids,gold,c["anchor"],c["base"],result,eligible,params)
            row.update(status="historical_grouped_meta_oof")
            metrics.append(row)
            errors.append(err)
            pred[view+"_"+name]=result
            delta=(err[-1]<=10).astype(int)-(err[-2]<=10).astype(int)
            audit[view+"_"+name]=np.bincount(fold,weights=delta).astype(int).tolist()
    np.savez_compressed(OUT/"predictions.npz",qids=qids,**pred)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (OUT/"fold_nets.json").write_text(json.dumps(audit,indent=2))
    update_experiments(metrics)
    append_errors(errors)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
