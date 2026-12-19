"""Partial covariance of text similarities inside a taxonomy leaf.
Use the supplied categories of fitting items only. Every catalog candidate
has an omitted block so it cannot serve as its own memory. A within-leaf
derangement destroys identity bridges while preserving category information.
"""
from pathlib import Path
import time
import numpy as np
from sklearn.preprocessing import normalize
from local_postings import OUT as L,matrix,N,DEV
from main import records
from threadpoolctl import threadpool_limits

OUT=L.parent/'v414_partial'
OUT.mkdir(exist_ok=True)
K=4
def streams():
    z=np.load(L/'layout.npz')
    assert len(np.unique(z['gold']))==len(z['gold'])
    mapping={v:i for i,v in enumerate(z['qids'][:N])}
    labels=[None]*N
    for row in records(Path('data/train_gold.json')):
        if row['query_id'] in mapping:labels[mapping[row['query_id']]]=row['category_path']
    assert all(labels)
    cat,leaf=np.unique(labels,return_inverse=True)
    fold=np.load(L/'crossfit.npz')['fold']
    g=z['gold'][:N]
    route=np.random.default_rng(304414).integers(K,size=50000)
    route[g]=fold
    q=matrix('q')
    d=matrix('title')*2.5+matrix('body')+matrix('store')*3
    phrase=z['meta'][:,0]
    def featurize(x,df,n):
        # Cap the most frequent generic terms. Never compute IDF from held reviews.
        ix=(df>=2)&(df<.12*n)
        h=x[:,ix].tocsr()
        weights=np.log((n+.5)/(df[ix]+.5))**.72*(1-.5*phrase[ix])
        h.data=(np.log1p(h.data)*weights[h.indices]).astype('f')
        return normalize(h)
    q=featurize(q,q[:N].getnnz(0),N)
    d=featurize(d,z['df'],50000)
    return g,leaf,fold,route,q,d
def prepare():
    if all((OUT/f'block{k}.npz').exists() for k in range(K)):return
    t=time.perf_counter()
    g,leaf,fold,route,q,d=streams()
    setup=time.perf_counter()-t
    for k in range(K):
        path=OUT/f'block{k}.npz'
        if path.exists():continue
        t=time.perf_counter()
        rng=np.random.default_rng(304414+k)
        rows=np.where(fold!=k)[0]
        rows=rows[np.argsort(leaf[rows],kind='stable')]
        docs=np.flatnonzero(route==k)
        assert not np.intersect1d(docs,g[rows]).size
        # Query representation and document representation are separate.
        r=q[rows];b=d[g[rows]]
        qr=(q[N:]@r.T).toarray()
        coef=np.empty_like(qr);topic=np.empty_like(qr)
        perm=np.arange(len(rows))
        boundaries=np.r_[0,1+np.flatnonzero(np.diff(leaf[rows])),len(rows)]
        for l,h in zip(boundaries[:-1],boundaries[1:]):
            s=slice(l,h);n=h-l
            topic[:,s]=qr[:,s].mean(1,keepdims=True)
            if n==1:
                coef[:,s]=0.
                continue
            rr,bb=r[s],b[s]
            gram=(rr@rr.T+bb@bb.T).toarray()
            center=np.eye(n)-1./n
            # Local ridge on the joint product kernel. Constant leaf effects
            # cannot contribute to this coordinate.
            inverse=center@np.linalg.solve(center@gram@center+.55*np.eye(n),center)
            coef[:,s]=qr[:,s]@inverse.astype('f')
            u=rng.permutation(np.arange(l,h));perm[u]=np.roll(u,1)
        assert np.array_equal(leaf[rows],leaf[rows[perm]])
        assert np.isfinite(coef).all()
        norm=np.linalg.norm(topic,axis=1,keepdims=True)
        topic=topic/np.maximum(norm,.01)
        coef=coef/np.maximum(np.linalg.norm(coef,axis=1,keepdims=True),.01)
        # Catalog x fitting anchors, never all query x catalog scores.
        gram_path=OUT/f'gallery{k}.npy'
        table=np.lib.format.open_memmap(gram_path,mode='w+',dtype='float16',shape=(len(docs),len(rows)))
        bp=b.T.tocsr()
        for j in range(0,len(docs),512):
            sl=slice(j,j+512)
            table[sl]=normalize((d[docs[sl]]@bp).toarray())
        table.flush();del table
        np.savez(path,coef=coef.astype('e'),topic=topic.astype('e'),perm=perm,docs=docs,seconds=time.perf_counter()-t,setup=setup)
        print('conditional block',k,len(docs),len(rows),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    with threadpool_limits(3):prepare()
