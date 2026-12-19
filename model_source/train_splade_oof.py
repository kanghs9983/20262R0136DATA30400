"""Train on SPLADE's natural top 40. Every fit prediction comes from a product-disjoint booster."""
import json
import sys
import time
import numpy as np
import lightgbm as lgb

from splade_full_mining import OUT,CACHE,split
from splade_origin_features import pools,DEPTH


def features(name,version):
    x=np.load(OUT/f"{name}_base.npy",mmap_mode="r")
    if version in ("v221","v222","v223"):
        x=np.concatenate([x,np.load(OUT/f"{name}_origin.npy")],axis=2)
    if version in ("v222","v223"):
        x=np.concatenate([x,np.load(OUT/f"{name}_phrase.npy")],axis=2)
    return x


def predict(model,x):
    score=model.predict(x.reshape(-1,x.shape[2]),num_threads=4,raw_score=True)
    return score.reshape(x.shape[:2])


def audit(score,candidates,truth,prev):
    order=np.argsort(-score,axis=1,kind="stable")
    match=candidates==truth[:,None]
    after=np.take_along_axis(match,order,1)
    old=np.take_along_axis(match,np.argsort(-prev,axis=1,kind="stable"),1) if prev is not None else match
    a,b=after[:,:10].any(1),old[:,:10].any(1)
    return dict(available=int(match.any(1).sum()),prior=int(b.sum()),ranked=int(a.sum()),
                gain=int((a&~b).sum()),loss=int((b&~a).sum()),size=len(a),
                first=int(after[:,0].sum()),five=int(after[:,:5].any(1).sum()))


def run(version):
    assert version in ("v220","v221","v222","v223")
    dest=OUT/f"{version}_scores.npz"
    if dest.exists():
        return
    ids,train,fold=split()
    sets={k:(rows,c) for k,rows,c in pools()}
    fit=sets["train"][1]
    target=ids[train]
    labels=fit==target[:,None]
    assert fit.shape==(len(train),DEPTH) and (labels.sum(1)<=1).all()
    assert not np.intersect1d(target,ids[15200:]).size
    x=features("train",version)
    if version=="v223":
        with np.load(OUT/"outside.npz") as z:
            outside=features("outside",version)
            valid=z["valid"]
            extra_y=z["items"]==target[:,None]
            assert np.isin(z["items"][valid],target).all()
            assert not (extra_y.any(1)&labels.any(1)).any()
    xdev=features("dev",version)
    xtest=features("held",version)
    pred=np.full(labels.shape,np.nan,np.float32)
    models=[]
    seconds=0.
    inference=0.
    for k in range(4):
        tr,ev=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        assert not np.intersect1d(target[tr],target[ev]).size
        path=OUT/f"{version}_{k}.txt"
        if path.exists():
            booster=lgb.Booster(model_file=str(path))
            seconds+=float(path.with_suffix(".seconds").read_text())
        else:
            start=time.perf_counter()
            # Same hyperparameters as v217 isolate the hard-pool distribution shift.
            model=lgb.LGBMClassifier(n_jobs=4,n_estimators=110,learning_rate=.06,num_leaves=15,
                                     min_child_samples=90,reg_lambda=6,verbosity=-1,random_state=304217)
            train_x,train_y=x[tr].reshape(-1,x.shape[2]),labels[tr].ravel()
            if version=="v223":
                train_x=np.vstack((train_x,outside[tr][valid[tr]]))
                train_y=np.r_[train_y,extra_y[tr][valid[tr]]]
            model.fit(train_x,train_y)
            del train_x,train_y
            elapsed=time.perf_counter()-start
            seconds+=elapsed
            booster=model.booster_
            booster.save_model(str(path))
            path.with_suffix(".seconds").write_text(str(elapsed))
        start=time.perf_counter()
        pred[ev]=predict(booster,x[ev])
        models.append(booster)
        inference+=time.perf_counter()-start
        print(version,"fold",k,"fit seconds",round(seconds,1),flush=True)
    start=time.perf_counter()
    dev=np.mean([predict(m,xdev) for m in models],0)
    held=np.mean([predict(m,xtest) for m in models],0)
    assert np.isfinite(pred).all() and np.isfinite(held).all() and np.isfinite(dev).all()
    inference+=time.perf_counter()-start
    ref=OUT/"v217_matched.npz"
    if not ref.exists():
        old=lgb.Booster(model_file=str(CACHE/"admission.txt"))
        np.savez_compressed(ref,dev=predict(old,features("dev","v220")),
                            held=predict(old,features("held","v220")))
    with np.load(ref) as old:
        rows,items=sets["dev"]
        summary=dict(oof_vs_raw=audit(pred,fit,target,None),
                     dev_vs_raw=audit(dev,items,ids[rows],None),
                     dev_vs_v217=audit(dev,items,ids[rows],old["dev"]),
                     importance=np.mean([b.feature_importance(importance_type="gain") for b in models],0).tolist(),
                     train_seconds=seconds,inference_seconds=inference)
    (OUT/f"{version}_fit.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(dest,oof=pred,dev=dev,held=held,fold=fold)
    print(version,summary["oof_vs_raw"],summary["dev_vs_v217"],flush=True)


if __name__=="__main__":
    run(sys.argv[1])
