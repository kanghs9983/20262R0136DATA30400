"""Calibrate conditional relevance of tail items and rivals on a single paired product fold."""
from contextlib import ExitStack
import time
import subprocess
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from cross_rival_panels import WIDE,OUT as PREVIOUS
from three_way_evidence import OUT as THREE,K
from slate_coverage import HEADS,SOURCE
from evaluate_cross_rivals import record
from expanded_candidate_union import append_errors
from retrieval_audit import update_experiments

OUT=Path("outputs/v232_conditional")
VIEWS=("main","alternate")


def gather(idx,catalog,x):
    match=idx[:,:,None]==catalog[:,None,:]
    return np.where(match.any(2),np.take_along_axis(x,match.argmax(2),axis=1),np.nan)


def data(extension=None):
    with ExitStack() as st:
        def read(path):
            return st.enter_context(np.load(path))
        w=read(WIDE/"plan.npz")
        qids,gold=w["qids"],w["gold"]
        a,b=[read(OUT.parent/h/"predictions.npz") for h in HEADS]
        old=read(OUT.parent/"v103_cross_swap/swap_predictions.npz")
        prior=read(PREVIOUS/"v228_predictions.npz")
        landmarks=read(OUT.parent/"v124_paired_landmark/evidence.npz")
        terms=read(OUT.parent/"v125_term_identity/scores.npz")
        s=read(SOURCE/"plan.npz")
        blind=read(THREE/"predictions.npz")
        assert all(np.array_equal(qids,z["qids"]) for z in (a,b,old,prior,landmarks,terms,s,blind))
        m=read(THREE/"scores.npz")
        z=read(THREE/"items.npz")
        routes=read(OUT.parent/"v230_three_way/union.npz")["rank"][16000:]
        # First five protected. Conditional calibration compares all contestable slots at once.
        cases=[]
        for i,v in enumerate(VIEWS):
            anchor=w[v+"_anchor"]
            base=prior[v+"_v228_joint_veto"]
            free=(anchor==base).all(1)
            tail=z["held"][:,11*i:11*i+11]
            assert np.array_equal(tail[:,:5],anchor[:,5:])
            candidates=np.hstack([tail,z["items"][16000:]])
            offset=K+i*11
            scores=np.hstack([m["held"][:,offset:offset+11],m["held"][:,:K]])
            additions=[]
            for slate,batch in zip(np.hstack([anchor,tail[:,5:]]),blind["blind"],strict=True):
                seen=set(slate)
                additions.append([j for j in batch if j not in seen][:10])
            items=np.hstack([tail,np.asarray(additions)])
            if extension is not None:
                assert np.array_equal(extension["qids"],qids)
                items=np.hstack([items,extension["items"][i]])
                candidates=np.hstack([candidates,extension["items"][i]])
                scores=np.hstack([scores,extension["scores"][i]])
            assert (np.diff(np.sort(items),axis=1)>0).all()
            tri=gather(items,candidates,scores)
            assert np.isfinite(tri).all()
            pool=a[v+"_pool"]
            assert all(np.array_equal(pool,t[v+"_pool"]) for t in (b,landmarks,terms))
            one,two=[gather(items,pool,t[v+"_probability"]) for t in (a,b)]
            valid=(one>0)&(two>0)
            indexed=w[v+"_known"][items]
            legacy=gather(items,old["pool"],old[v+"_probability"])
            land=gather(items,pool,landmarks[v])
            term=gather(items,pool,terms[v])
            raw=gather(items,routes,np.broadcast_to(np.arange(300),routes.shape))
            def logprob(x):
                return np.log(np.nan_to_num(x).clip(1.e-5,1.))
            # Nuisance features and intercepts are identical for the ablation.
            log_a,log_b=logprob(one),logprob(two)
            head=(log_a+log_b)*.5
            old_prob=logprob(legacy)
            pos=np.broadcast_to(np.arange(items.shape[1]),items.shape)
            cols=[head,abs(log_a-log_b),old_prob,~np.isfinite(legacy),np.nan_to_num(land),
                  np.where(np.isfinite(term),term,0),~np.isfinite(term),indexed,pos<5,
                  np.maximum(4-pos,0),pos>=11]
            if extension is not None:
                cols.append(pos>=21)
            # Include only product evidence and slot indicators. No query or product identity.
            router=[tri,-np.log1p(np.nan_to_num(raw,nan=300))]
            fixed=(s["anchor"][i,:,5:]!=anchor[:,5:])|~valid[:,:5]
            cases.append(dict(anchor=anchor,base=base,free=free,protect=fixed,items=items,
                              x=np.stack(cols+router,2).astype(float),valid=valid,
                              match=(items==gold[:,None])&valid,known=indexed))
        return qids,gold,cases


def predict(x,y,mask,fit,held,export=False):
    # Both views of the same product are always either in fit or held.
    tr=fit[y[fit].any(1)]
    mu=x[tr][mask[tr]].mean(0)
    sd=x[tr][mask[tr]].std(0).clip(.1)
    a=((x[tr]-mu)/sd).clip(-6,6)
    def objective(beta):
        z=np.where(mask[tr],a@beta,-np.inf)
        logp=z-logsumexp(z,axis=1,keepdims=True)
        # Half weight for each view. Ridge regularizes weakly identified coefficients.
        grad=np.einsum("ij,ijk->k",np.exp(logp)-y[tr],a)*.5+5*beta
        return -.5*logp[y[tr]].sum()+2.5*(beta@beta),grad
    fit_result=minimize(objective,np.zeros(x.shape[2]),jac=True,method="L-BFGS-B")
    assert fit_result.success
    if export:
        return mu,sd,fit_result.x
    return (((x[held]-mu)/sd).clip(-6,6)@fit_result.x),fit_result.x/sd


def crossfit(cases,gold):
    n=len(gold)
    y,mask,x=[np.concatenate([c[k] for c in cases]) for k in ("match","valid","x")]
    assert (y.sum(1)<=1).all()
    val=np.full((len(x),x.shape[1],2),np.nan)
    coefs=[]
    folds=np.empty(n,int)
    for k,(a,b) in enumerate(GroupKFold(4).split(gold,groups=gold)):
        assert not np.intersect1d(gold[a],gold[b]).size
        folds[b]=k
        for j,design in enumerate((x[:,:,:-2],x)):
            idx=np.r_[b,n+b]
            val[idx,:,j],weights=predict(design,y,mask,np.r_[a,n+a],idx)
            if j:
                coefs.append(weights)
    assert np.isfinite(val).all()
    logit=np.where(mask[:,:,None],val,-np.inf)
    loss=-(logit-logsumexp(logit,axis=1,keepdims=True))[y].mean(0)
    print("paired conditional NLL without / with triple model",loss,"evidence weights",np.mean(coefs,0)[-2:],flush=True)
    return val.reshape(2,n,-1,2),folds,np.stack(coefs),loss


def run():
    OUT.mkdir(exist_ok=True)
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    t=time.perf_counter()
    qids,gold,cases=data()
    cache=OUT/"posterior.npz"
    if not cache.exists():
        start=time.perf_counter()
        logits,fold,weights,loss=crossfit(cases,gold)
        np.savez(cache,qids=qids,logits=logits,fold=fold,weights=weights,loss=loss,seconds=time.perf_counter()-start)
    with np.load(cache) as z:
        assert np.array_equal(z["qids"],qids)
        logits,fold,loss=z["logits"],z["fold"],z["loss"]
        params=dict(commit=rev,start=t,train_seconds=float(z["seconds"]),gpu_mib=None,
                    command="three_way_posterior.py",inference_seconds=None)
    metrics,errors,pred=[],[],{}
    for j,c in enumerate(cases):
        v=VIEWS[j]
        full=logits[j]
        margin=full[:,5:,None,:]-full[:,None,:5,:]
        valid=c["free"][:,None,None]&~c["protect"][:,None,:]&c["valid"][:,5:,None]
        eligible=c["free"]&c["match"][:,5:].any(1)&(~c["protect"]).any(1)
        for tag,gap in (("prior",margin[...,0]),("triple",margin[...,1]),("agree",margin.min(3))):
            rank=np.where(valid,gap,-np.inf).reshape(len(gold),-1)
            rows=np.flatnonzero(rank.max(1)>np.log(2.))
            add,remove=np.divmod(rank[rows].argmax(1),5)
            result=c["base"].copy()
            result[rows,remove+5]=c["items"][rows,add+5]
            name="v232_"+tag
            row,err=record(name,v,qids,gold,c["anchor"],c["base"],result,eligible,params)
            row.update(status="historical_grouped_meta_oof",conditional_nll=float(loss[int(tag=="triple")]) if tag!="agree" else None)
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
