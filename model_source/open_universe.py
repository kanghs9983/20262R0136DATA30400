"""Attach every unseen alternative to the strong nested reader.
Only query-local data, no insertion, and no use of truth to choose the 300."""
import time,sys
import numpy as np
from scipy.special import logsumexp
from chance_panel import banks
from universe_event_rank import dest,OUTPUT,dep,sha,save,commit,threadpool_limits,BLOCK,X
from universe_cache import C
from deep_records import (training,pairs,split,check,design,provenance)
from outside_packet import slate,NAMES,V
from event_supply import JOIN
D=X/'open'
D.mkdir(exist_ok=True)
ROOT=C/'open'
ROOT.mkdir(exist_ok=True)
META=D/'data.npz'
def dst(n):return ROOT/(str(n)+'.npz')
def proof():
    return [sha(p) for p in [OUTPUT,JOIN,*map(slate,NAMES)]]+[s for i in range(4) for s in provenance(i)]

def panel(i,mask):
    g,f,tr,b,h=design()
    q,p,_,k=block=training(i)
    np.testing.assert_array_equal(q,np.tile(tr[b[tr]!=i],2))
    assert not np.isin(g[q],g[tr[b[tr]==i]]).any()
    s=np.full(p.shape,np.nan,'f')
    for u in pairs(i):
        fit,ev=split(i,u,block)
        a=check(i,u,fit,ev)
        s[h[q]==u]=a['scores']
    assert np.isfinite(s).all()
    # Select a training task by which half of the mirrored trial withheld
    # its reference. This flag and this selection never enter inference.
    view=np.repeat(np.arange(2),len(q)//2)
    use=~mask[view,i,h[q],g[q]]
    np.testing.assert_array_equal(np.sort(q[use]),tr[b[tr]!=i])
    return q[use],p[use],k[use],s[use],view[use]

def run():
    tic=time.perf_counter()
    if META.exists():
        z=np.load(META)
        assert z['proof'].tolist()==proof()
        assert z['files'].tolist()==[sha(dst(n)) for n in [*range(4),*NAMES]]
        print('open data verified')
        return
    g,f,tr,b,h=design()
    mask,sources=banks()
    a=np.load(OUTPUT)
    assert a['proof'].tolist()==dep()
    np.testing.assert_array_equal(tr,a['q'])
    packs={}
    for n in [*range(4),*NAMES]:
        if isinstance(n,int):
            q,p,k,s,view=panel(n,mask)
            i=n
        else:
            z=np.load(slate(n))
            q,p,k=(z[t] for t in ('q','p','k'))
            np.testing.assert_array_equal(q,np.tile(tr,2))
            s=np.empty(0)
            view=np.repeat(np.arange(2),len(tr))
            i=4
        np.testing.assert_array_equal(k,mask[view[:,None],i,h[q,None],p])
        assert np.all(np.diff(np.sort(p,1),axis=1)>0)
        print(n,len(q),round(time.perf_counter()-tic,1),flush=True)
        packs[n]=dict(q=q,p=p,k=k,s=s,view=view,ix=tr.searchsorted(q),
                      inside=np.full((*p.shape,3),np.nan,'f'),
                      outside=np.full(len(q),np.nan,'f'),best=np.full((len(q),10),np.nan,'f'),
                      ids=np.full((len(q),10),-1,'i'))
    for j,digest in enumerate(a['hashes']):
        assert sha(dest(j))==digest
        raw=np.load(dest(j))
        for n,z in packs.items():
            r=np.where(z['ix']//BLOCK==j)[0]
            if not len(r):continue
            i=n if isinstance(n,int) else 4
            live=~mask[z['view'][r],i,h[z['q'][r]]]
            m=z['ix'][r]%BLOCK
            p=z['p'][r]
            z['inside'][r]=raw[:,m[:,None],p].transpose(1,2,0)
            left=raw[-1,m].copy()
            left[~live]=-np.inf
            complete=logsumexp(left,axis=1)
            left[np.arange(len(p))[:,None],p]=-np.inf
            z['outside'][r]=logsumexp(left,axis=1)
            take=np.argpartition(-left,10,axis=1)[:,:10]
            score=np.take_along_axis(left,take,1)
            order=np.argsort(-score,1,kind='stable')
            z['best'][r]=np.take_along_axis(score,order,1)
            z['ids'][r]=np.take_along_axis(take,order,1)
            inside=np.where(z['k'][r],-np.inf,z['inside'][r,:,-1])
            np.testing.assert_allclose(np.logaddexp(logsumexp(inside,1),z['outside'][r]),complete,atol=.00004)
        if j%40==0:print('universe',j,round(time.perf_counter()-tic,1),flush=True)
    for n,z in packs.items():
        assert all(np.isfinite(x).all() for x in z.values())
        assert (z['ids']>=0).all()
        if n in NAMES:
            np.testing.assert_array_equal(z['ids'],np.load(JOIN)['ids'][-1])
        if dst(n).exists():
            old=np.load(dst(n))
            for k,v in z.items():np.testing.assert_array_equal(v,old[k])
        else:save(dst(n),**z)
    save(META,proof=proof(),files=[sha(dst(n)) for n in packs],seconds=time.perf_counter()-tic,
         commit=commit(),bank=sources)
    print('open data verified',flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run()
