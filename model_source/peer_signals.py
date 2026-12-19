"""Independent catalog prior for cold products. Estimate distributions of
five-review event statistics from *other* products in two disjoint fit groups.
The candidate's own reviews never enter its reference neighborhood. Price and
category are not available. Store agreement is a soft locality cue only.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from family_inputs import OUT,LOCAL,H,N,FOLD,FIT
from local_witness import bank

K=96

def indices(k):
    if k==4:q=np.arange(H,H+4000)
    else:q=np.flatnonzero(FOLD==k)
    # Use similar sample sizes on calibration, held, and history.
    ref=np.flatnonzero((FOLD<3)&(FOLD!=(k if k<3 else 2)))
    assert not np.intersect1d(q,ref).size
    return q,ref

def profile(meta,length=None):
    if length is None:length=np.log1p(np.diff(bank().indptr).reshape(-1,5))
    time=meta[:,:,0]
    # Shift in time is a difference in days; no sorting of individual users.
    return np.column_stack([time.min(1),time.mean(1),time.max(1),np.log1p(np.ptp(time,axis=1)),
        np.sin(2*np.pi*time/365.25).mean(1),np.cos(2*np.pi*time/365.25).mean(1),
        meta[:,:,1].mean(1),meta[:,:,1].std(1),meta[:,:,2].mean(1),
        meta[:,:,3].mean(1),length.mean(1),length.std(1)]).astype('f')

def neighbors(doc,title,store,gold,ref):
    r=gold[ref]
    a=doc[r].T
    b=title[r].T
    result=[]
    for i in range(0,len(doc),512):
        x=torch.arange(i,min(i+512,len(doc)),device=doc.device)
        same=(store[x,None]==store[r])&(store[x,None]>0)
        s=(doc[x]@a+title[x]@b)*.5
        s+=.18*same
        s.masked_fill_(x[:,None]==r,-torch.inf)
        score,j=s.topk(24,1)
        rr=ref[j]
        assert not (gold[rr]==x[:,None]).any()
        result.append((rr,score,same.gather(1,j).float()))
    return [torch.cat(t) for t in zip(*result)]

def features(p,q,links,signals,local):
    rows,sim,same=links
    w=F.softmax(14*sim,1)
    vi=signals[rows]
    bg=signals[local]
    sd=bg.std(0).clamp(min=.01)
    mi=(vi*w[:,:,None]).sum(1)
    sig=((vi-mi[:,None]).square()*w[:,:,None]).sum(1).sqrt().clamp(min=sd*.25)
    # Local distribution relative to the background for several product traits.
    true=signals[q,None]
    h=(true-mi[p])/sig[p]
    absolute=h.abs()
    contrast=(true-bg.mean(0))/sd
    ll=.5*(contrast.square()-h.square())-torch.log(sig[p]/sd)
    a=[h[:,:,1],absolute[:,:,1],absolute[:,:,3],absolute[:,:,4:6].mean(2)]
    for l,r in [(0,3),(3,6),(6,8),(8,10),(10,12)]:
        a.extend([absolute[:,:,l:r].mean(2),ll[:,:,l:r].mean(2)])
    # Multi-modal peer timelines are not summarized well by a single date.
    d=true[:,:,None,:3]-vi[p][:,:,:,:3]
    for width in [60.,365.,1095.]:
        mass=torch.exp(-d.abs()/width).mean(3)
        a.extend([(w[p]*mass).sum(2),mass.amax(2)])
    return torch.stack(a,2)

@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    z=np.load(OUT/'local.npz')
    def put(x):return torch.as_tensor(x,device='cuda')
    gold=put(z['g'])
    doc,title,body,vec=[put(z[k].astype('f')) for k in ('desc','title','body','vec')]
    store=put(z['store'])
    evidence=put(profile(z['meta']))
    mined=np.load(LOCAL/'mined.npz')['rank']
    for k in range(5):
        dst=OUT/f'peers{k}.npz'
        if dst.exists():continue
        t=time.perf_counter()
        q,ref=indices(k)
        p=put(mined[q,:K].astype('int64'))
        link=neighbors(doc,title,store,gold,put(ref))
        rows,sim,shared=link
        context=torch.stack([sim[:,0],sim.mean(1),sim.std(1),shared.mean(1)],1)
        foot=[]
        for h in range(0,len(q),96):
            ix=put(q[h:h+96])
            r=p[h:h+96]
            part=[torch.log1p(torch.arange(K,device='cuda')).expand(len(ix),-1)]
            for field in (doc,title,body):
                val=vec[ix]@field[r].transpose(1,2)
                part.extend([val.mean(1),val.amin(1),val.amax(1),val.std(1)])
            x=torch.cat([torch.stack(part,2),context[r]],2)
            f=features(r,ix,link,evidence,put(ref))
            foot.append(torch.cat([x,f],2).cpu().numpy())
        arr=np.vstack(foot)
        assert np.isfinite(arr).all()
        np.savez(dst,x=arr,q=q,p=p.cpu().numpy().astype('i'),ref=ref,neighbors=rows.cpu().numpy().astype('i'),
                 width=x.shape[2],seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
        print('panel',k,len(q),round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':run()
