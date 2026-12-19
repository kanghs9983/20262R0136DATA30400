"""Create an independent proxy for selecting between cold items.

Each fit block uses the retrieval models that excluded those products.
Only raw catalog ranks and features are reused from the old cohorts. Their
choice heads were calibrated on the development labels and are not read.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import normalize
from local_mistake_transfer import bank,project,T as ERR
from v522_benchmark import ROOT,LOCAL,N,DEV
from reference_verifier import save

T=ROOT/'v618_recovery'
T.mkdir(exist_ok=True)
C=ROOT/'v319_cohorts'
W=48

def gather(a,i):
    return a[np.arange(len(a))[:,None],i]

def dots(q,d,p):
    # Narrow chunks, no materialized query x catalog grid.
    result=[]
    for i in range(0,len(p),48):
        sl=slice(i,i+48)
        result.append(np.einsum('nad,nbd->nba',q[sl],d[p[sl]],optimize=False))
    return np.concatenate(result)

def prepare():
    if all((T/f'panel{j}.npz').exists() for j in range(5)):return
    g,group,r,x,d=bank()
    folds=np.load(LOCAL/'crossfit.npz')['fold']
    assert np.array_equal(group[g],folds)
    assert not np.intersect1d(g,np.load(LOCAL/'layout.npz')['gold'][N:]).size
    for j in range(5):
        dst=T/f'panel{j}.npz'
        if dst.exists():continue
        t=time.perf_counter()
        z=np.load(C/f'market{j}.npz')
        v=np.load(ROOT/f'v271_views/vectors{j}.npz')
        if j<4:
            rows=z['take'][DEV:];p=z['p0'][DEV:];a=z['s0'][DEV:]
            assert np.array_equal(rows,np.flatnonzero(folds==j))
            tr=np.flatnonzero(folds!=j)
            query=r[rows]
        else:
            rows=z['take'];p=z['p0'];a=z['s0']
            assert np.array_equal(rows,np.arange(N,N+DEV+4000))
            tr=np.arange(N)
            query=x
        assert np.array_equal(rows,v['ev']) and not np.intersect1d(rows,tr).size
        assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
        # The cold competition excludes all products in this training bank.
        eligible=np.ones(50000,bool);eligible[g[tr]]=False
        assert eligible[p].sum(1).min()>=W
        # A common coordinate system for each competition. All four metrics
        # omit the complete development and historical populations.
        mats=[np.load(ROOT/f'v527_large/metric{k}.npz') for k in (range(4) if j==4 else [j])]
        M=np.mean([f['M'] for f in mats],axis=0)
        f=np.load(ERR/f'bank{j}.npz')
        assert np.array_equal(f['tr'],tr)
        q=normalize(query-f['center'])
        train=normalize(r[tr]-f['center'])
        error=project(q,train,[np.zeros_like(train),f['err']])[1]
        bias=np.sum((d@M)*d,axis=1)
        dense=dots(np.stack([q,q@M],1),d,p)
        metric=dense[:,:,1]-.5*bias[p]
        # Fixed proxy before seeing any development outcomes.
        base=24*metric+8*a[:,:,0]+1.5*np.log1p(a[:,:,1])
        i=np.argsort(-np.where(eligible[p],base,-np.inf),axis=1,kind='stable')[:,:W]
        p=gather(p,i)
        assert eligible[p].all()
        views=dots(v['q'][rows].astype('f'),v['docs'].astype('f'),p)
        np.testing.assert_allclose(views[:,:,0],gather(a,i)[:,:,0],atol=.002)
        score=gather(base,i)
        residual=24*dots(error[:,None,:],d,p)[:,:,0]
        side=np.stack([score,24*gather(metric,i),24*gather(dense[:,:,0],i),
            8*views[:,:,0],np.log1p(gather(a,i)[:,:,1]),residual,
            8*views[:,:,1:].min(2),8*views[:,:,1:].max(2),8*views[:,:,1:].std(2)],axis=2)
        assert np.isfinite(side).all()
        elapsed=time.perf_counter()-t
        save(dst,p=p,rows=rows,x=side,seconds=elapsed)
        print('out of group',j,'queries',len(rows),'seconds',round(elapsed,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(3):prepare()
