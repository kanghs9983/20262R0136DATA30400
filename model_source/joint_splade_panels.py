"""v224. Joint lexical/expanded token evidence for the incumbent ten and six challengers."""
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

from splade_full_mining import OUT as MINE,CACHE,WIDE,split
from sparse_memory_encode import load_tokens,windows
from memory_views import encoding,words

OUT=Path("outputs/v224_listwise")
K=16


def panels():
    ids,train,fold=split()
    with (np.load(MINE/"fit_pool.npz") as fit,np.load(MINE/"v222_scores.npz") as scorer,
          np.load(MINE/"outside.npz") as outside,np.load(WIDE/"plan.npz") as w,
          np.load(CACHE/"catalog.npz") as test,
          np.load(OUT.parent/"v102_long_cross/training_tokens.npz") as tok,
          np.load(OUT.parent/"v128_transfer/local_mapping.npz") as mp):
        assert np.array_equal(fold,scorer["fold"]) and outside["valid"].all()
        first=fit["items"][:,:40]
        def sort(items,s):
            return np.take_along_axis(items,np.argsort(-s,axis=1,kind="stable"),1)
        chosen=sort(first[train],scorer["oof"])
        # Eight independently mined competitors plus two high SPLADE results form a proxy top ten.
        # Do not include labels in panel creation or pass ordering features to the model.
        f=np.column_stack([outside["items"],chosen[:,:8]])
        dev=sort(first[15200:],scorer["dev"])
        inv=np.argsort(mp["catalog_permutation"])
        assert np.array_equal(inv[tok["dev_target"]],ids[15200:16000])
        candidates=inv[tok["dev_items"]]
        d=[]
        for row,rivals,bank in zip(dev,candidates,first[15200:],strict=True):
            other=[p for p in dict.fromkeys(rivals) if p not in bank][:8]
            assert len(other)==8
            d.append(other+row[:8].tolist())
        held=sort(test["rank"][:,:40],scorer["held"][:,:40])
        cases=[]
        for v in ("main","alternate"):
            anchor=w[v+"_anchor"]
            extra=np.array([[x for x in b if x not in a][:6] for a,b in zip(anchor,held,strict=True)])
            cases.append(np.column_stack((anchor,extra)))
        qids=w["qids"]
    items=np.vstack((f,d,*cases)).astype(np.int32)
    rows=np.r_[train,15200:16000,16000:20000,16000:20000]
    assert items.min()>=0 and items.max()<50000 and (np.diff(np.sort(items,axis=1),axis=1)>0).all()
    assert not np.intersect1d(ids[train],ids[15200:]).size
    # Only fit groups supply optimization targets. Dev and held labels stay in local caches.
    match=f==ids[train,None]
    labels=np.where(match.any(1),match.argmax(1),K)
    partition=np.zeros(len(labels),np.int8)
    partition[np.random.default_rng(304224).permutation(len(labels))[:1200]]=1
    np.savez_compressed(OUT/"labels.npz",labels=labels,partition=partition)
    np.savez_compressed(OUT/"panels.npz",items=items,rows=rows,qids=qids,fold=fold,labels=labels)
    print("fit/dev/held",len(train),len(d),len(cases)*len(held),"fit abstain",int((labels==K).sum()),
          "fit challenger",int(((labels>=10)&(labels<K)).sum()),flush=True)
    return rows,items


def token_block(query,document,literal,exact,weight,rows,items,review):
    # One trainable interaction per matched term. Competing titles share many generic expansions.
    # Local term frequency is computed only from this query's panel.
    n=len(items)
    qidx=5*rows+review
    source=query[qidx]
    field=document[items.ravel()]
    repeated=np.repeat(np.arange(n),K)
    dot=field.multiply(source[repeated]).tocsr()
    dot.eliminate_zeros()
    term=dot.indices
    pair=np.repeat(np.arange(n*K),np.diff(dot.indptr))
    group=pair//K
    qnorm=np.sqrt(np.asarray(source.multiply(source).sum(1)).ravel()).clip(min=1)
    dnorm=np.sqrt(np.asarray(field.multiply(field).sum(1)).ravel()).clip(min=1)
    _,idx,freq=np.unique(group*query.shape[1]+term,return_inverse=True,return_counts=True)
    local=np.log((K+1)/(freq[idx]+1))
    qword=np.asarray(literal[qidx[group],term]).ravel()
    dword=np.asarray(exact[items.ravel()[pair],term]).ravel()
    value=dot.data
    # Keep the leading six contributions per review and product, with a full-score remainder.
    order=np.lexsort((-value,pair))
    rank=np.arange(len(order))-dot.indptr[pair[order]]
    keep=order[rank<6]
    token=np.zeros((n*K,6,6),np.float16)
    data=np.stack((value/8.,value/(qnorm[group]*dnorm[pair])*10,weight[term]/6.,local/2.,qword,dword),1)
    token[pair[keep],rank[rank<6]]=data[keep]
    total=np.asarray(dot.sum(1)).ravel()
    summary=np.stack([total/40,total/(qnorm[repeated]*dnorm),np.diff(dot.indptr)/24,dnorm/20],1)
    return token.reshape(n,K,6,6),summary.reshape(n,K,4).astype(np.float16)


def prepare():
    OUT.mkdir(exist_ok=True)
    rows,items=panels()
    ids,rv,doc,idf,special=load_tokens()
    x=encoding("splade")
    d=encoding("splade","catalog")
    literal=words(windows(rv,idf,special),x.shape[1]).sign()
    exact=words(doc[:,:64],x.shape[1]).sign()
    weight=np.log1p(len(doc)/(1+np.bincount(d.indices,minlength=d.shape[1])))
    weight[special]=0
    start=time.perf_counter()
    for first in range(0,len(rows),2000):
        file=OUT/f"token_{first:05}.npz"
        if file.exists():
            continue
        tokens,stats=[],[]
        for j in range(first,min(first+2000,len(rows)),128):
            sl=slice(j,min(j+128,first+2000))
            block=[token_block(x,d,literal,exact,weight,rows[sl],items[sl],r) for r in range(5)]
            tokens.append(np.stack([b[0] for b in block],2))
            stats.append(np.stack([b[1] for b in block],2))
        data=np.concatenate(tokens)
        features=np.concatenate(stats)
        assert np.isfinite(data).all() and np.isfinite(features).all()
        with file.with_suffix(".tmp").open("wb") as handle:
            np.savez_compressed(handle,token=data,summary=features)
        file.with_suffix(".tmp").replace(file)
        print(first+len(data),round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        prepare()
