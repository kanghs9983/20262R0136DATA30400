"""Fit the conditional metadata channel on a disjoint donor partition only."""
import numpy as np
import time
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from arena_input import D,R,L,M,split,save,vectors,matrix,threadpool_limits,SEED
from template_calendar import basis

def train():
    if (D/'clock.npz').exists():return
    start=time.perf_counter()
    g,f=split()
    u=np.load(R/'v332_family/local.npz')
    assert np.array_equal(u['g'][:M],g)
    m=u['meta'][:M]
    d=np.sort(m[:,:,0],axis=1)
    a=d[f==0]
    ref=np.stack([a[:,0],a[:,2],a[:,4],a[:,4]-a[:,0],a[:,1]-a[:,0],a[:,4]-a[:,3]],1)
    y=np.c_[basis(d,ref),m[:,:,1:].mean(1),m[:,:,1:].std(1),m[:,:,1:].min(1)]
    known=y[f==0]
    y=np.clip((y-known.mean(0))/known.std(0).clip(.01),-4,4).astype('f')
    docs=vectors('passage',50000)
    docs=normalize(docs-docs.mean(0))
    lex=matrix('title').astype('f')+1.5*matrix('store').astype('f')+.25*matrix('body').astype('f')
    lex.data[:]=np.log1p(lex.data)
    lex=normalize(lex)
    donors=g[f==0]
    # Never predict a listing using its own linked history, even for negatives.
    color=np.random.default_rng(SEED+1).integers(0,4,50000)
    out=np.zeros((50000,y.shape[1]),'f')
    for c in range(4):
        train=color[donors]!=c
        ids=donors[train]
        x=docs[ids].T
        w=lex[ids].T.tocsr()
        def kernel(ix):
            z=docs[ix]@x
            return .5*(z+z*z)+(lex[ix]@w).toarray()
        cov=kernel(ids)
        cov.flat[::len(ids)+1]+=.6
        coef=solve(cov,y[f==0][train],assume_a='pos')
        for ix in np.array_split(np.where(color==c)[0],12):out[ix]=kernel(ix)@coef
    assert np.isfinite(out).all()
    save('clock',prior=out,y=y,seconds=time.perf_counter()-start)
    print('clock',len(donors),round(time.perf_counter()-start,1))

def features(q,p,clock):
    z=clock['prior'][p]
    y=clock['y'][q,None,:]
    chunks=[slice(0,12),slice(12,24),slice(24,36),slice(36,None)]
    return np.stack([a for i in chunks for a in ((z[:,:,i]*y[:,:,i]).sum(-1),
                 np.square(z[:,:,i]).sum(-1))],axis=-1)

if __name__=='__main__':
    with threadpool_limits(3):train()
