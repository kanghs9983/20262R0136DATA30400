"""Make unseen reference proposals for both the mirrored and held lists.
Only inner panels use retrieval again. No target-dependent filtering."""
import time
import numpy as np
import torch
from whole_route import (Inputs,fixed,train,retrieve,FIT,D,R,V,sha,save,design,
                         SOURCE,source,dest,proof,pace,commit,threadpool_limits)
from bridge_nested import folder
from deep_mirrors import training,split,check,pairs,mirror
from graph_full_run import base,OLD

OUT=D/'nested'
OUT.mkdir(exist_ok=True)
ADMIT=64

def path(i,u,v):return OUT/f'{i}_{u}_{v}.npz'
def memory(i,u,v):return source(v,u) if i==u//2 else folder(i)/f'{v}{u}.npz'
def evidence(i,u,v):
    older=[SOURCE,OLD/f'sampled{i}.npz',dest(v,u)] if i==u//2 else [mirror(i,u)]
    return [sha(f) for f in (FIT,memory(i,u,v),*older)]

def shortlist(orig,k,s,ids,raw,inside):
    # Use the same number of fresh candidates regardless of the mask.
    fresh=np.empty(ids.shape,bool)
    for a in range(0,len(ids),64):
        t=slice(a,a+64)
        fresh[t]=~(ids[t,:,None]==orig[t,None,:]).any(2)
    ix=np.argsort(~fresh,axis=1,kind='stable')[:,:ADMIT]
    pick=lambda x:np.take_along_axis(x,ix,1)
    assert pick(fresh).all() and k.any(1).all()
    assert np.isfinite(s).all() and np.isfinite(inside).all()
    return dict(p=orig,k=k,s=s,new=pick(ids),joint=pick(raw),rank=ix+1,
                best=raw[:,0],memory=np.where(k,inside,-1e6).max(1))

def run():
    data=None
    g,f,tr,b,h=design()
    a=np.load(SOURCE)
    for i in range(4):
        ev=b[a['q']]==i
        q,p,k=[a[w][ev] for w in ['q','p','k']]
        held=(q,p,base(i,q,p)[1],k)
        block=training(i)
        for u in [2*i,2*i+1,*pairs(i)]:
            testing=u//2==i
            if testing:
                rows=tuple(x[h[q]==u] for x in held)
            else:
                fit,rows=split(i,u,block)
                inner=check(i,u,fit,rows)
                rows=(rows[0],rows[1],inner['scores'],rows[3])
            for v,item in zip(V,zip(*(np.split(x,2) for x in rows))):
                dst=path(i,u,v)
                sig=evidence(i,u,v)
                if dst.exists():
                    assert np.load(dst)['inputs'].tolist()==sig
                    continue
                t=time.perf_counter()
                query,products,scores,mask=item
                panel=np.load(memory(i,u,v))
                bank=panel['bank']
                assert np.array_equal(query,panel['q'])
                assert (f[bank]<3).all() and not (h[bank]==(u^1)).any()
                assert np.array_equal(np.isin(products,g[bank]),mask)
                if testing:
                    z=np.load(dest(v,u))
                    assert np.array_equal(z['q'],query) and z['proof'].tolist()==proof(v,u)
                    ids,raw,inside=[z[w] for w in ('ids','score','within')]
                    peak=0.
                else:
                    assert not (b[bank]==i).any() and not (b[query]==i).any()
                    if data is None:
                        data=Inputs()
                        train(data)
                        net=fixed()
                    torch.cuda.reset_peak_memory_stats()
                    ids,raw,inside,_=retrieve(data,net,query,bank,v,products,mask)
                    peak=torch.cuda.max_memory_allocated()/2**20
                out=shortlist(products,mask,scores,ids[-1],raw[-1],inside[-1])
                assert np.isin(out['new'],g[bank]).all()
                save(dst,q=query,inputs=sig,seconds=time.perf_counter()-t,peak=peak,
                     commit=commit(),**out)
            if data is not None:pace()
        print('outer',i,'panels 16',flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()
