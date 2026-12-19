"""Cross-set evidence between disjoint text windows, conditioning on the current listing.
All requests have a separate retrieval bank. Labels are absent from the feature routine."""
from pathlib import Path
import time,json
import numpy as np
import torch
from bridge_context import C,OUT,REV,verified,N,save,threadpool_limits
from bridge_embed import R
from bridge_cross import states
from strong_bank import D as BASE,VIEWS,design,SEED
from bridge_nested import folder,parts
from local_history import SLOTS

D=R/'linked_memory'
D.mkdir(exist_ok=True)
W=64
def jobs(v,phase):
    g,f,tr,b,h=design()
    z=dict(np.load(BASE/'panel.npz'))
    split=np.split(np.arange(len(z['rows'])),2)[VIEWS.index(v)]
    for j in ([8] if phase=='reserve' else range(8)):
        ix=split[h[z['rows'][split]]==j]
        def item(destination,suffix,q,p,k,s):
            bank=np.load(destination/f'{v}{j}.npz')['bank']
            if phase=='train':assert (f[bank]<3).all()
            else:assert (f[bank]<=3).all()
            index=np.full(50000,-1,'i')
            index[g[bank]]=bank
            ref=index[p[:,:W]]
            assert np.array_equal(k[:,:W],ref>=0) and (ref<N).all()
            return suffix,v,j,q,p[:,:W],ref,s[:,:W]
        yield item(BASE,'out',*(z[key][ix] for key in ('rows','p','k','s')))
        if phase=='train':
            for i in range(4):
                if j not in parts(i):continue
                a=np.load(folder(i)/f'train{v}{j}.npz')
                yield item(folder(i),f'inner{i}',*(a[key] for key in ('q','p','k','s')))

def batch(v,qi,ri,doc,ctx,ids,word,meta,idf):
    l,r=SLOTS[v]
    assert not set(l)&set(r)
    left=qi[:,None]*5+np.asarray(l)
    right=ri[:,None]*5+np.asarray(r)
    # Keep only genuine cross-side comparisons. Never expose individual right inputs.
    x,y=ctx[left],ctx[right]
    a,b=ids[left],ids[right]
    content=word[doc]
    def amounts(tokens):
        seen=(tokens[...,None]==content[:,None,None,:]).any(-1)
        return torch.stack([idf[tokens],idf[tokens]*(~seen)],-1)
    sx,sy=amounts(a),amounts(b)
    mask=(a[:,:,None,:,None]!=0)&(b[:,None,:,None,:]!=0)
    sim=(x.flatten(1,2)@y.flatten(1,2).transpose(1,2)).view(-1,2,20,3,20).transpose(2,3)
    sim=sim.masked_fill(~mask,0).clamp_min_(0)
    exact=mask&(a[:,:,None,:,None]==b[:,None,:,None,:])
    # Every edge receives ordinary coverage and coverage after removing catalog pieces.
    def coverage(same,sim,weights):
        den=weights.sum(3).clamp_min(.05)
        strongest=sim.amax(4).float()
        exact=same.any(4)
        return torch.cat(((weights*strongest[...,None]).sum(3)/den,
                          (weights*exact[...,None]).sum(3)/den,
                          (weights*exact[...,None]).amax(3),
                          (weights*strongest.square()[...,None]).amax(3)),3)
    c=coverage(exact,sim,sx[:,:,None])
    d=coverage(exact.transpose(3,4),sim.transpose(3,4),sy[:,None])
    m=meta[left][:,:,None]
    n=meta[right][:,None]
    dt,stars,votes,verified_flag=(m-n).abs().unbind(3)
    window=(torch.maximum(m[...,0],n[...,0])-torch.minimum(m[...,0],n[...,0])).clamp_min(1)
    # Joint mark contradictions. Never compare a right observation to all five query records.
    gap=(torch.log1p(dt)-5)/2
    ordering=(m[...,0]-n[...,0]).sign()*(m[...,2]-n[...,2])
    activity=(m[...,2]>0)^(n[...,2]>0)
    marks=torch.stack([gap,stars/4,votes/2,verified_flag,ordering/2,activity.float(),
           gap*activity,torch.exp(-window/30),torch.exp(-window/365)],3)
    return torch.cat([marks,c,d],3).half().cpu().numpy()

@torch.inference_mode()
def run(phase='train'):
    verified()
    torch.set_num_threads(2)
    g,f,tr,b,h=design()
    ctx,ids=states('q')
    z=np.load(R/'v332_family/local.npz')
    dig=z['digest'][:N]
    meta=torch.as_tensor(z['meta'][:N].reshape(-1,4),device='cuda').float()
    idf=torch.as_tensor(np.load(C/'idf.npz')['w'],device='cuda')/10
    word=torch.as_tensor(np.load(OUT/'inputs.npz')['passage'][:,3:],device='cuda')
    for v in VIEWS:
        path=D/f'{phase}_{v}.npz'
        if path.exists():continue
        start=time.perf_counter()
        tasks=list(jobs(v,phase))
        def pairs(q,ref):
            a,j=np.where(ref>=0)
            return q[a]*N+ref[a,j].astype('i8')
        keys=np.unique(np.concatenate([pairs(q,ref) for _,_,_,q,p,ref,s in tasks]))
        qi=keys//N;ri=keys%N
        if phase=='train':assert (f[qi]<3).all() and (f[ri]<3).all()
        out=[]
        l,r=SLOTS[v]
        for j in range(0,len(keys),1024):
            a=qi[j:j+1024];b0=ri[j:j+1024]
            assert not (dig[a][:,l,None]==dig[b0][:,None,r]).any()
            out.append(batch(v,a,b0,g[b0],ctx,ids,word,meta,idf))
        support=np.concatenate(out)
        assert np.isfinite(support).all()
        save(path,keys=keys,x=support,revision=REV,seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20)
        print(v,len(keys),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()
