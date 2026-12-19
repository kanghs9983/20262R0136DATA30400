"""Encode candidate-independent posting features and sparse hits for task-only training."""
import time
import numpy as np
from scipy import sparse as sp
from local_postings import OUT, N, DEV, matrix

K=64

def tables():
    t0=time.perf_counter()
    meta=np.load(OUT/'layout.npz')
    q=matrix("q")
    s=matrix("store")
    t=matrix("title")
    b=matrix("body")
    d=(t+s+b).tocsr()
    d.sort_indices()
    df=meta['df'].astype('f')
    term=d.indices
    x=np.empty((d.nnz,15),np.float32)
    x[:,0]=np.log(50001/(df[term]+.5))/10
    x[:,1:4]=meta['meta'][term]
    pos=d.copy()
    pos.data=np.arange(d.nnz,dtype='i')+1
    for i,f in enumerate([t,s,b]):
        x[:,4+i]=0
        v=f.copy()
        v.data.fill(1)
        loc=v.astype(np.int32).multiply(pos).tocsr()
        loc.sort_indices()
        assert np.array_equal(loc.indices,f.indices)
        x[loc.data-1,4+i]=np.log1p(f.data)
        x[:,7+i]=np.repeat(np.log1p(np.diff(f.indptr))/5,np.diff(d.indptr))
        x[:,10+i]=np.log1p(f.getnnz(axis=0)[term])/10
    # Only the fit reviews enter the background frequencies. No pair labels are needed.
    fq=q[:N].getnnz(axis=0)
    x[:,13]=np.log1p(fq[term])/10
    x[:,14]=np.clip(np.log((1+df[term]*N/50000)/(1+fq[term]))/4,-1,1)
    ptr=pos.astype(np.int64)
    ptr.data=np.arange(d.nnz,dtype=np.int64)*8+1
    sp.save_npz(OUT/'ptr.npz',ptr,compressed=False)
    np.save(OUT/'post.npy',x)
    print('postings',x.shape,round(time.perf_counter()-t0,1),flush=True)

def matches(q,ptr,pool,start):
    # Each product posting has a unique pointer. Low bits encode 1..5 review votes.
    q=q.astype(np.int64,copy=False)
    for i in range(0,len(pool),96):
        p=pool[i:i+96]
        row=np.repeat(np.arange(start+i,start+i+len(p)),p.shape[1])
        h=q[row].multiply(ptr[p.ravel()]).tocsr()
        h.sort_indices()
        n=(h.data%8).astype('i')
        assert (n>0).all()
        idx=(h.data//8//n).astype('i')
        yield idx,n,np.diff(h.indptr),p.ravel()

def cache():
    if (OUT/'matches.npz').exists():return
    if not (OUT/'post.npy').exists():tables()
    begin=time.perf_counter()
    q=matrix('q')
    ptr=matrix('ptr')
    rank=np.load(OUT/'mined.npz')['rank'][:N,:K].copy()
    g=np.load(OUT/'layout.npz')['gold'][:N]
    natural=(rank==g[:,None]).any(1)
    # Training only. Teacher fitting uses natural groups, never inserted targets.
    rank[~natural,-1]=g[~natural]
    ii,nn,ct,_=zip(*matches(q,ptr,rank,0))
    np.savez(OUT/'matches.npz',idx=np.concatenate(ii),n=np.concatenate(nn).astype('u1'),
             ct=np.concatenate(ct),pool=rank,natural=natural,seconds=time.perf_counter()-begin)
    print('training groups',len(rank),natural.sum(),sum(map(len,ii)),flush=True)

if __name__=='__main__':
    cache()
