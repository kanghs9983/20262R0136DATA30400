"""Paired v197 comparison: exchange, no-match veto, grouped keep action, and prior support."""
import json
import subprocess
import time
import numpy as np
from scipy.special import logsumexp,softmax

from joint_splade_panels import OUT,K
from splade_full_mining import WIDE,split
from slate_coverage import SOURCE,HEADS
from semantic_all_slots import score
from expanded_candidate_union import append_errors
from retrieval_audit import describe,ranks_of,update_experiments
from prepare_long_cross import save_npz


def actions(logits):
    keep=logsumexp(np.column_stack((logits[:,:10],logits[:,K])),axis=1)
    return np.column_stack((keep,logits[:,10:K]))


def diagnose(logits,labels):
    y=np.where((labels>=10)&(labels<K),labels-9,0)
    act=actions(logits)
    choice=act.argmax(1)
    return dict(size=len(y),present=int((labels<K).sum()),missing=int((labels==K).sum()),
                first=int((logits[:,:K].argmax(1)==labels).sum()),
                correctly_missing=int(((labels==K)&(logits.argmax(1)==K)).sum()),
                true_additions=int((y>0).sum()),chosen=int((choice>0).sum()),
                correct_additions=int(((choice==y)&(y>0)).sum()),
                correct_keep=int(((choice==0)&(y==0)).sum()),
                keep_nll=float(-np.log(softmax(act,1)[np.arange(len(y)),y].clip(1e-12)).mean()))


def choose(items,logits,previous=None,sources=None):
    anchor=items[:,:10]
    extra=items[:,10:]
    tail=anchor[:,5:]
    available=np.ones(tail.shape,bool) if previous is None else tail==previous[:,5:]
    margin=logits[:,10:K,None]-logits[:,None,5:10]
    merit=np.where(available[:,None,:],margin,-np.inf)
    cases={"margin":merit,"none_veto":np.where((logits[:,10:K]>logits[:,K:])[:,:,None],merit,-np.inf)}
    # The top action must beat the combined probability of keeping the original slate.
    action=actions(logits)
    keep=action[:,1:]>action[:,:1]
    cases["keep"]=np.where(keep[:,:,None],merit,-np.inf)
    if sources is not None:
        odds=[]
        for pool,prob in sources:
            left=score(extra,pool,prob)
            right=score(tail,pool,prob)
            available &= right>0
            odds.append(np.log(left.clip(1e-12))[:,:,None]-np.log(right.clip(1e-12))[:,None,:])
        # Use the v217 fixed criterion without optimizing on the 4k comparison.
        total=margin+np.mean(odds,axis=0)
        ok=available[:,None,:]&(margin>np.log(2))&(total>2*np.log(2))
        cases["joint"]=np.where(ok,total,-np.inf)
        cases["joint_veto"]=np.where(ok & (logits[:,10:K,None]>logits[:,K:,None]),total,-np.inf)
    for tag,value in cases.items():
        flat=value.reshape(len(anchor),-1)
        rows=np.flatnonzero(flat.max(1)>0)
        add,drop=np.divmod(flat[rows].argmax(1),5)
        final=anchor.copy()
        final[rows,5+drop]=extra[rows,add]
        assert (np.diff(np.sort(final,axis=1),axis=1)>0).all()
        yield tag,final


def run():
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    start=time.perf_counter()
    ids,train,fold=split()
    training=json.loads((OUT/"joint224.json").read_bytes())
    audit,metrics,errors,predictions={},[],[],{}
    with (np.load(OUT/"panels.npz") as z,np.load(OUT/"labels.npz") as split_file,
          np.load(OUT/"joint224.npz") as model,np.load(SOURCE/"plan.npz") as p,
          np.load(WIDE/"plan.npz") as w,np.load(OUT.parent/HEADS[0]/"predictions.npz") as a,
          np.load(OUT.parent/HEADS[1]/"predictions.npz") as b):
        qids,gold=w["qids"],w["gold"]
        assert all(np.array_equal(s["qids"],qids) for s in (p,z,a,b))
        assert np.array_equal(z["rows"][:len(train)],train)
        check=split_file["partition"]==1
        assert not np.intersect1d(ids[train[check]],ids[train[~check]]).size
        assert np.array_equal(z["labels"],split_file["labels"])
        audit["fit_monitor"]=diagnose(model["check"],z["labels"][check])
        items=z["items"][len(train):]
        raw=model["scores"]
        assert raw.shape==(8800,K+1) and np.isfinite(raw).all()
        dev=items[:800]
        target=ids[15200:16000]
        match=dev==target[:,None]
        audit["development"]=diagnose(raw[:800],np.where(match.any(1),match.argmax(1),K))
        initial=(dev[:,:10]==target[:,None]).any(1)
        audit["proxy"]={"base_hits":int(initial.sum())}
        for tag,final in choose(dev,raw[:800]):
            new=(final==target[:,None]).any(1)
            audit["proxy"][tag]=[int((~initial&new).sum()),int((initial&~new).sum())]
        print("development",audit["development"],audit["proxy"],flush=True)
        for i,v in enumerate(("main","alternate")):
            section=slice(800+4000*i,800+4000*(i+1))
            panel,values=items[section],raw[section]
            anchor=panel[:,:10]
            assert np.array_equal(anchor,w[v+"_anchor"])
            before=ranks_of(anchor,gold)
            available=(panel==gold[:,None]).any(1)
            positive=panel==gold[:,None]
            audit[v]=diagnose(values,np.where(positive.any(1),positive.argmax(1),K))
            audit[v]["eligible_misses"]=int((available&(before>10)).sum())
            sources=[(s[v+"_pool"],s[v+"_probability"]) for s in (a,b)]
            for tag,final in choose(panel,values,p["anchor"][i],sources):
                assert np.array_equal(final[:,:5],anchor[:,:5])
                assert np.all((final!=anchor).sum(1)<=1)
                key="v224_"+tag
                after=ranks_of(final,gold)
                row=describe(key,after,10,before,v,"historical_paired","evaluate_joint_splade.py",
                             time.perf_counter()-start,candidate_hit=available)
                row.update(git_commit=rev,baseline_version="v197",baseline_r10=float((before<=10).mean()),
                           qwen_allowed=False,train_seconds=training["train_seconds"],gpu_peak_mib=training["gpu_mib"],
                           inference_seconds=training["inference_seconds"],validation_queries=len(gold),
                           changed_queries=int((final!=anchor).any(1).sum()))
                print(v,key,row["r10"],row["new_hits"],row["lost_hits"],row["changed_queries"],flush=True)
                metrics.append(row)
                errors.append((key,v,qids,before,after))
                predictions[v+"_"+key]=final
    save_npz(OUT/"predictions.npz",qids=qids,**predictions)
    for name,val in (("metrics",metrics),("audit",audit)):
        (OUT/(name+".json")).write_text(json.dumps(val,indent=2)+"\n")
    update_experiments(metrics)
    append_errors(errors)


if __name__=="__main__":
    run()
