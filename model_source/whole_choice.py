"""Only fixed history seats can be edited. Cold products are immutable.
No learned threshold and no row from a held proposal is used to train."""
import numpy as np
import time
from whole_route import (D,R,dest,proof,source,SOURCE,ARMS,V,sha,save,
                         commit,threadpool_limits)
from reader_ceiling import read,locked

ANCHOR=R/'deep_graph/race.npz'
LOCK=D/'choices.npz'
TAGS=['deep','centroid','geometry','joint','external']
def inputs():
    return [sha(SOURCE),sha(ANCHOR),*[sha(dest(v,i)) for v in V for i in range(8)]]

def decide(top,mask,full,bank):
    nslots=mask.sum(1)
    rows,cols=np.where(mask)
    pos=(mask.cumsum(1)-1)[rows,cols]
    res=np.broadcast_to(top,(len(TAGS),*top.shape)).copy()
    res[1:4,rows,cols]=bank[:,rows,pos]
    # Primary expansion: one new reference, only when the whole-bank
    # winner is outside all 300 nominees. No opportunity to erase a
    # previously retained cold item, even if the probe is ambiguous.
    new=~(bank[-1,:,0,None]==full).any(1)
    take=np.flatnonzero(new&(nslots>0))
    last=top.shape[1]-1-mask[:,::-1].argmax(1)
    res[-1,take,last[take]]=bank[-1,take,0]
    assert (np.diff(np.sort(res,axis=-1),axis=-1)>0).all()
    assert (res[:,~mask]==top[~mask]).all()
    return res

def run():
    if LOCK.exists():
        assert np.load(LOCK)['inputs'].tolist()==inputs()
        return
    t=time.perf_counter()
    snap=locked(ANCHOR,read(ANCHOR.parent/'result.json')['race']['source'])
    a=np.load(SOURCE)
    q,p,k=[a[x] for x in ('q','p','k')]
    assert np.array_equal(q,snap['q']) and snap['tags'][-1]=='deep'
    order=snap['orders'][-1,:,:10]
    orig=np.take_along_axis(p,order,1)
    keep=np.take_along_axis(k,order,1)
    y=np.full((len(TAGS),len(q),10),-1,'i')
    for v,part in zip(V,np.split(np.arange(len(q)),2)):
        for j in range(8):
            z=np.load(dest(v,j))
            assert z['proof'].tolist()==proof(v,j) and z['arms'].tolist()==ARMS
            idx=part[np.searchsorted(q[part],z['q'])]
            assert np.array_equal(q[idx],z['q']) and not (y[:,idx]>=0).any()
            y[:,idx]=decide(orig[idx],keep[idx],p[idx],z['ids'])
    assert (y>=0).all() and (y<50000).all() and np.array_equal(y[0],orig)
    save(LOCK,inputs=inputs(),q=q,pred=y,tags=TAGS,commit=commit(),seconds=time.perf_counter()-t)
    print('frozen',sha(LOCK)[:12],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run()
