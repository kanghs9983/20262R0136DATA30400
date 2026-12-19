"""v231. Align three retrieval signals on each review and each competing product."""
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from three_way_retrieval import OUT as TRI, sources,WIDE,split
from e5_catalog_gpu import vectors
from memory_views import encoding
from cross_rival_panels import CROSS

OUT=Path("outputs/v231_three_evidence")
K=64


def panels():
    with np.load(TRI/"union.npz") as r:
        routes=sources()
        # Balance the union without ever inserting a training, dev or validation label.
        shortlist=np.hstack([a[:,:20] for a in routes]+[r["rank"][:,:K]])
        items=np.array([list(dict.fromkeys(row))[:K] for row in shortlist],np.int32)
    assert items.shape==(20000,K) and (np.diff(np.sort(items),axis=1)>0).all()
    with np.load(WIDE/"plan.npz") as w,np.load(CROSS/"scores.npz") as panels:
        assert np.array_equal(panels["qids"],w["qids"])
        held=np.hstack([panels["panels"][j,0, :,5:] for j in (0,1)])
    return items,held,routes


def rowsum(x):
    return np.asarray(x.sum(1)).reshape(-1)


def lexical(q,d):
    x=q.multiply(d).tocsr()
    # dot, highest single contribution and number of different supporting terms
    return [rowsum(x),x.max(axis=1).toarray().ravel(),np.diff(x.indptr)]


def build():
    OUT.mkdir(exist_ok=True)
    items,held,routes=panels()
    ids,train,fold=split()
    for rows in (train,np.arange(15200,16000),np.arange(16000,20000)):
        print("natural coverage",len(rows),int((items[rows]==ids[rows,None]).sum()),flush=True)
    plan=OUT/"items.npz"
    if plan.exists():
        with np.load(plan) as z:
            assert np.array_equal(items,z["items"]) and np.array_equal(held,z["held"])
    else:
        np.savez(plan,items=items,held=held)
    align(OUT,items,held,routes,train)


def align(folder,items,held,routes,train,first_row=0,official=None,prepare=None):
    td=sparse.load_npz(TRI/"product.npz")
    tfroot=TRI if official is None else folder
    tr,tq=[sparse.load_npz(tfroot/(s+".npz")) for s in ("review","query")]
    sr=encoding("splade") if official is None else official[0]
    sd=encoding("splade","catalog")
    sq=sr[::5]
    for j in range(1,5):
        sq=sq.maximum(sr[j::5])
    dr,qr=vectors("passage")[0],vectors("query")[0]
    er=encoding("e5").reshape(20000,5,-1)
    # Fit-only query centers remove the generic review direction of dense embeddings.
    ecent=er[train].mean((0,1),dtype=np.float64).astype(np.float32)
    qcent=qr[train].mean(0,dtype=np.float64).astype(np.float32)
    if official is not None:
        qr,er=official[1:]
    dc=dr-dr.mean(0)
    for first in range(first_row,len(items),1000):
        if prepare is not None:
            prepare(first)
        dest=folder/f"pairs_{first:05}.npz"
        if dest.exists():
            continue
        t=time.perf_counter()
        blocks=[]
        for start in range(first,first+1000,64):
            if start>=len(items):
                break
            sl=slice(start,min(start+64,first+1000,len(items)))
            c=items[sl]
            if first>=16000 and official is None:
                c=np.hstack([c,held[start-16000:sl.stop-16000]])
            di=c.ravel()
            qi=np.repeat(np.arange(start,sl.stop),c.shape[1])
            tf,sp=td[di],sd[di]
            raw,doc=dr[c],dc[c]
            def dot(x,y):
                return np.einsum("bkd,bd->bk",x,y).ravel()
            panel=lexical(tq[qi],tf)+lexical(sq[qi],sp)+[dot(raw,qr[sl]),dot(doc,qr[sl]-qcent)]
            for src in routes:
                match=c[:,:,None]==src[sl,None,:]
                rank=np.where(match.any(2),match.argmax(2),300)
                panel.append(np.log1p(rank).ravel())
            reviews=[]
            for j in range(5):
                rr=5*qi+j
                f=lexical(tr[rr],tf)+lexical(sr[rr],sp)+[dot(raw,er[sl,j]),dot(doc,er[sl,j]-ecent)]
                reviews.append(np.column_stack(f))
            f=np.column_stack([*panel,*reviews]).astype(np.float32).reshape(*c.shape,-1)
            assert np.isfinite(f).all()
            blocks.append(f)
        elapsed=time.perf_counter()-t
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez(f,x=np.vstack(blocks),seconds=elapsed)
        dest.with_suffix(".tmp").replace(dest)
        if first%4000==0:
            print("aligned",first+1000,round(elapsed,2),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        build()
