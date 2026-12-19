"""Identify lexical and expanded terms in SPLADE matches without using ID features."""
import time
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from splade_full_mining import OUT,CACHE,WIDE,split
from memory_views import encoding,words
from sparse_memory_encode import load_tokens,windows
from splade_admission import evidence

DEPTH=40


def pools():
    ids,train,fold=split()
    with (np.load(OUT/"fit_pool.npz") as a,np.load(CACHE/"catalog.npz") as b,
          np.load(WIDE/"plan.npz") as w):
        yield "train",train,a["items"][train,:DEPTH]
        yield "dev",np.arange(15200,16000),a["items"][15200:,:DEPTH]
        # Compare tail items even if they did not enter the new first stage.
        tail=np.column_stack([w[v+"_anchor"][:,5:] for v in ("main","alternate")])
        yield "held",np.arange(16000,20000),np.column_stack([b["rank"][:,:DEPTH],tail])


def base():
    query=encoding("splade")
    docs=encoding("splade","catalog")
    for name,rows,items in pools():
        path=OUT/(name+"_base.npy")
        if path.exists():
            continue
        t=time.perf_counter()
        x=evidence(query,docs,rows,items)
        assert np.isfinite(x).all()
        np.save(path,x)
        print(name,"base",x.shape,round(time.perf_counter()-t,1),flush=True)


def origins(extra=None,provided=None,folder=OUT):
    if provided is None:
        query=encoding("splade")
        docs=encoding("splade","catalog")
        ids,reviews,document,idf,special=load_tokens()
        assert np.array_equal(ids,split()[0])
    else:
        query,docs,reviews,document,idf,special=provided
    width=docs.shape[1]
    literal=words(windows(reviews,idf,special),width).sign()
    present=words(document[:,:64],width).sign()
    maximum=query[::5]
    support=literal[::5]
    expansion=query[::5].sign()
    for j in range(1,5):
        maximum=maximum.maximum(query[j::5])
        support=support+literal[j::5]
        expansion=expansion+query[j::5].sign()
    rarity=np.log1p(len(document)/(1+np.bincount(docs.indices,minlength=width))).astype(np.float32)
    rarity[special]=0.
    # Literal overlap, one-sided expansion, paraphrase-only match, and repeat support.
    qlit=maximum.multiply(support.sign()).tocsr()
    dlit=docs.multiply(present).tocsr()
    qexp=maximum-qlit
    dexp=docs-dlit
    batches=pools() if extra is None else [extra]
    for name,rows,items in batches:
        path=folder/(name+"_origin.npy")
        if path.exists():
            continue
        t=time.perf_counter()
        parts=[]
        for first in range(0,len(rows),128):
            sl=slice(first,first+128)
            c=items[sl]
            ri=np.repeat(rows[sl],c.shape[1])
            di=c.ravel()
            blocks=[]
            for q,d in [(qlit,dlit),(qlit,dexp),(qexp,dlit),(qexp,dexp)]:
                joint=q[ri].multiply(d[di]).tocsr()
                blocks.append(np.diff(joint.indptr))
                blocks.append(np.asarray(joint.sum(1)).ravel())
                joint.data*=rarity[joint.indices]
                blocks.append(np.asarray(joint.sum(1)).ravel())
                blocks.append(joint.max(axis=1).toarray().ravel())
            for votes in (support,expansion):
                shared=docs[di].multiply(votes[ri]).tocsr()
                shared.data*=rarity[shared.indices]
                blocks.append(np.asarray(shared.sum(1)).ravel())
                blocks.append(shared.max(axis=1).toarray().ravel())
            parts.append(np.stack(blocks,1).reshape(*c.shape,-1))
        x=np.concatenate(parts).astype(np.float32)
        assert np.isfinite(x).all()
        np.save(path,x)
        print(name,"origins",x.shape,round(time.perf_counter()-t,1),flush=True)


if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "--origin" in sys.argv:
            origins()
        else:
            base()
