"""Catalog neighbors of each item using only other histories in authorized folds.
Ordering sees catalog text only. Never expose source identities to a model.
"""
import itertools,time
import numpy as np
from nest_neighbors import gallery,D,design,threadpool_limits
from bridge_embed import save

BANK=D/'chronology'
BANK.mkdir(exist_ok=True)
COUNT=16
def pools():
    for r in [2,1,0]:yield from itertools.combinations(range(4),r)

def path(omit):return BANK/('without'+''.join(map(str,sorted(omit)))+'.npz')
def allowed(omit):
    g,f,tr,b,h=design()
    return np.sort(np.r_[np.flatnonzero(f==0),tr[~np.isin(b[tr],omit)]])

def build():
    todo=[t for t in pools() if not path(t).exists()]
    if not todo:return
    start=time.perf_counter()
    m=gallery()
    g,f,tr,b,h=design()
    whole=allowed(())
    assert np.array_equal(whole,np.where(f<3)[0])
    cutoff=len(whole)
    doc=m[g[whole]].T.tocsr()
    flags={o:np.isin(whole,allowed(o)) for o in todo}
    slots={o:np.zeros((50000,COUNT),np.int32) for o in todo}
    weights={o:np.zeros((50000,COUNT),np.float32) for o in todo}
    for i in range(0,50000,128):
        rows=np.arange(i,min(i+128,50000))
        score=(m[rows]@doc).toarray()
        score[rows[:,None]==g[whole][None,:]]=-1
        assert np.isfinite(score).all()
        # Sort shortlisted neighbors by similarity. Zero scores have no influence.
        count=128
        while True:
            near=np.argpartition(-score,count-1,axis=1)[:,:count]
            raw=np.take_along_axis(score,near,1)
            near=np.take_along_axis(near,(-raw).argsort(1,kind='stable'),1)
            if all(flag[near].sum(1).min()>=COUNT for flag in flags.values()):break
            assert count<cutoff
            count=min(cutoff,count*2)
        for o,valid in flags.items():
            use=valid[near]
            take=near[use&(use.cumsum(1)<=COUNT)].reshape(len(rows),COUNT)
            slots[o][rows]=whole[take]
            weights[o][rows]=np.take_along_axis(score,take,axis=1)
    for o in todo:
        ids=slots[o]
        assert np.isin(ids,allowed(o)).all()
        assert not (g[ids]==np.arange(50000)[:,None]).any()
        assert (weights[o]>=0).all() and (np.diff(np.sort(ids,1),axis=1)>0).all()
        targets=allowed(o)
        perm=np.random.default_rng(304910).permutation(targets)
        shuffle=np.full(len(g),-1,'i')
        shuffle[targets]=perm
        # Remove any chance self edge from the negative control before scoring.
        idx=shuffle[ids]
        clash=g[idx]==np.arange(50000)[:,None]
        row,col=np.nonzero(clash)
        for a,c in zip(row,col):
            alt=perm[:COUNT+2]
            idx[a,c]=alt[~np.isin(alt,idx[a])&(g[alt]!=a)][0]
        assert np.isin(idx,targets).all() and not (g[idx]==np.arange(50000)[:,None]).any()
        save(path(o),ids=ids,other=idx,weights=weights[o],seconds=time.perf_counter()-start)
    print(len(todo),'catalog panels',round(time.perf_counter()-start,1))
if __name__=='__main__':
    with threadpool_limits(2):build()
