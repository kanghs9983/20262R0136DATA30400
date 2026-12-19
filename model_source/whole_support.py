"""Compare two probe reviews with three different references given the
catalog direction. Build the same pair representation in both roles."""
import time
import torch
import numpy as np
from whole_nested import (path,evidence,ADMIT,design,R,V,D,sha,save,threadpool_limits,
                          commit,pace)
from whole_bank import SLOTS,manifest
from identity_control import verified,vectors
from local_witness import bank,aggregate,amounts,pair
from bridge_embed import read,N
from torch.nn.functional import normalize

def cache(v):return D/f'support_{v}.npz'
def panels(v):return [path(i,u,v) for i in range(4) for u in range(8)]
def inputs(v):return [sha(f) for f in panels(v)]+manifest()+[sha(R/'v257_local_index/reviewhash.npz')]
def block(v):
    keys=[]
    for i in range(4):
        for u in range(8):
            z=np.load(path(i,u,v))
            assert z['inputs'].tolist()==evidence(i,u,v)
            keys.append(z['q'].astype('i8')[:,None]*50000+z['new'])
    return np.unique(np.concatenate(keys))

def lexical(view,B,pool):
    left,right=SLOTS[view]
    df=B[(pool[:,None]*5+np.array(right)).ravel()].getnnz(axis=0)
    n=len(pool)*3
    idf=np.log((n+1)/(df+.5)).astype('f')
    x,y=[aggregate(B,s,df>.06*n) for s in (left,right)]
    return x,y,idf,amounts(x,idf),amounts(y,idf)

@torch.inference_mode()
def semantic(x,d,m,q,r,p):
    # The memory and probe may have an unusually similar direction even
    # after removing the public product description. Estimate each member's
    # remaining evidence, retaining both extremes, not just the averages.
    a=x[q]; b=x[r]; w=d[p]
    aa=(a*w[:,None]).sum(2)
    bb=(b*w[:,None]).sum(2)
    left=a-aa[:,:,None]*w[:,None]
    right=b-bb[:,:,None]*w[:,None]
    other=(normalize(left,dim=2)@normalize(right,dim=2).transpose(1,2))
    residual=other.mean(2)
    alignment=other.mean(1)
    time_a=m[q,0];time_b=m[r,0]
    age=(time_a[:,:,None]-time_b[:,None,:]).abs()
    width=(time_b.amax(1)-time_b.amin(1))
    age_cost=torch.log1p(age.amin(2)/(90.+width[:,None]*.5))
    return torch.stack([aa.amin(1),aa.amax(1),bb.amin(1),bb.amax(1),bb.mean(1),
        (aa.mean(1)-bb.mean(1)).abs(),aa.mean(1)*bb.mean(1),
        residual.amin(1),residual.amax(1),alignment.amin(1),alignment.amax(1),
        other.amax((1,2)),other.amin((1,2)),residual.mean(1),
        (residual*aa).sum(1),age_cost.amax(1),age_cost.amin(1),torch.log1p(width)],1)

def run():
    verified()
    g,f,tr,b,h=design()
    pool=np.flatnonzero(f==0)
    B=bank()[:5*N]
    x=read()[0]
    x=normalize(torch.from_numpy(x-x[pool].mean((0,1))).cuda(),dim=2)
    d=vectors('passage',50000)
    d=normalize(torch.from_numpy(d-d.mean(0)).cuda(),dim=1)
    m=np.load(R/'v332_family/local.npz')
    meta=torch.from_numpy(m['meta'][:N]).cuda()
    dig=m['digest'][:N]
    rev=np.full(50000,-1,'i')
    eligible=np.flatnonzero(f<3)
    rev[g[eligible]]=eligible
    for v in V:
        dest=cache(v)
        keys=block(v)
        if dest.exists():
            z=np.load(dest)
            assert z['inputs'].tolist()==inputs(v) and np.array_equal(z['keys'],keys)
            continue
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        a,c,w,aa,cc=lexical(v,B,pool)
        l,r=SLOTS[v]
        order=l+r
        assert sorted(order)==list(range(5))
        chunks=[]
        for s in range(0,len(keys),4096):
            part=keys[s:s+4096]
            q,p=part//50000,part%50000
            t=rev[p]
            assert (t>=0).all() and not (dig[q][:,l,None]==dig[t][:,None,r]).any()
            z=pair(a,c,q,t,w,aa,cc)[:,[1,3,8,9,12,14,16,18]]
            z=np.log1p(z)
            # Keep the role-specific review indices explicit, never pass row
            # identity, target, or reference availability as input.
            li=torch.as_tensor(q[:,None]*5+np.array(l),device='cuda')
            ri=torch.as_tensor(t[:,None]*5+np.array(r),device='cuda')
            u=semantic(x.flatten(0,1),d,meta.flatten(0,1),li,ri,p)
            chunks.append(np.c_[z,u.cpu().numpy()])
            if s and s%262144==0:pace()
        out=np.vstack(chunks)
        assert np.isfinite(out).all()
        save(dest,keys=keys,values=out,inputs=inputs(v),seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print(v,len(out),out.shape[1],round(time.perf_counter()-start,1),flush=True)
        pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()
