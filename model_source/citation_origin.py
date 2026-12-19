"""Fit a reverse index from incidental mentions to the kinds of OTHER
products actually reviewed. The negative control breaks buyer/listing
pairings but preserves all vocabulary counts, lengths and document vectors."""
import time
from citation_law import D,LAW,lineage,design,index,packed,EDGES,save,sha,commit,threadpool_limits
from graph_inputs import CAT
import numpy as np

INDEX=D/'origin.npz'
def sources():return [sha(LAW),sha(CAT),sha(EDGES)]
def run():
    if INDEX.exists():
        assert np.load(INDEX)['proof'].tolist()==sources()
        return
    tic=time.perf_counter()
    g,f,tr,b,_=design()
    src=np.flatnonzero(f==0)
    assert not np.intersect1d(g[src],g[tr]).size
    a=np.load(EDGES)
    assert np.load(LAW)['proof'].tolist()==lineage()
    terms=np.unique(index('review',tr)[1])
    use=np.unique(a['term'])
    use=use[use>0]
    tok=terms[use-1]
    q=packed('review',tok,src)
    doc=sum(packed(n,tok)[g[src]] for n in ('title','features','description','store')).tocsr()
    doc.data.fill(1)
    buyer=sum(q[j::5] for j in range(5)).tocsr()
    buyer.data.fill(1)
    other=(buyer-buyer.multiply(doc)).tocsr()
    other.eliminate_zeros()
    assert not other.multiply(doc).nnz
    tot=np.asarray(other.sum(0)).ravel()
    valid=tot>0
    basis=other[:,valid].T.astype('f')
    # Compact the gallery to terms with positive support. Index zero is
    # an exact no-op, not a claim that the type was never mentioned.
    lookup=np.zeros(len(terms)+1,'i')
    lookup[use[valid]]=np.arange(1,valid.sum()+1)
    vec=np.load(CAT)[g[src]].astype('f').reshape(len(src),-1)/np.sqrt(2.)
    assert len(vec)==3840
    vec=(vec-vec.mean(0)).astype('f')
    rng=np.random.default_rng(304842)
    def center(v):
        # Scale the sum by sqrt(n) to give repeated, coherent reports
        # higher precision than an isolated source. Independent of q.
        z=basis@v/np.sqrt(tot[valid].astype('f'))[:,None]
        return np.pad(z.astype('f2'),((1,0),(0,0)))
    bank=np.stack([center(vec[rng.permutation(len(src))]),center(vec)])
    assert np.isfinite(bank).all()
    save(INDEX,bank=bank,lookup=lookup,proof=sources(),counts=tot[valid],src=src,
         seconds=time.perf_counter()-tic,commit=commit())
    print('supported terms and donor edges',valid.sum(),basis.nnz,'seconds',round(time.perf_counter()-tic,2))
if __name__=='__main__':
    with threadpool_limits(2):run()
