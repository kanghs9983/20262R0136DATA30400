"""Condition on a local empirical distribution of observed product eras.
No availability marker or absolute raw timestamp is shown to the learner.
"""
import numpy as np
import torch
from torch import nn
from scope_fit import D,design,Inputs,Reader,source,RACE,fit,threadpool_limits
from nest_replay import training
from nest_windows import path,allowed,pools
from bridge_embed import R,N

ARMS=['permuted_era','local_era']
def tensor(x):return torch.as_tensor(x,device='cuda')

def install(data):
    g,f,tr,b,h=design()
    schemes=list(pools())
    neighbors=[]
    mass=[]
    for omitted in schemes:
        z=np.load(path(omitted))
        docs=np.stack([z['other'],z['ids']])
        assert np.isin(docs,allowed(omitted)).all()
        assert not (g[docs]==np.arange(50000)[:,None]).any()
        assert (np.diff(np.sort(docs,axis=2),axis=2)>0).all()
        neighbors.append(docs);mass.append(z['weights'])
    data.near=tensor(np.stack(neighbors,axis=1))
    data.w=tensor(np.stack(mass))
    meta=np.load(R/'v332_family/local.npz')
    assert np.array_equal(g[:N],meta['g'][:N])
    date=meta['meta'][:N,:,0]
    data.years=tensor((np.sort(date,1)-17000.)/365.25).float()
    folds=np.full((5,N),-1,np.int32)
    for i in range(5):
        for j in range(4):
            mask=tr[b[tr]==j]
            omit=tuple(sorted({i,j}-{4}))
            pools0=allowed(omit)
            assert not np.isin(g[mask],g[pools0]).any()
            if i<4:assert not np.intersect1d(g[tr[b[tr]==i]],g[pools0]).size
            folds[i,mask]=schemes.index(omit)
    folds[4,np.flatnonzero(f==3)]=schemes.index(())
    data.schemes=tensor(folds)

@torch.no_grad()
def density(data,q,p,aligned):
    block=data.schemes[data.outer,q].long()[:,None]
    ids=data.near[int(aligned),block,p].long()
    sim=data.w[block,p].float().clamp_min(0.)
    mass=sim.square()
    w=mass/mass.sum(2,keepdim=True).clamp_min(.0001)
    observed=data.years[q,None,None]
    related=data.years[ids]
    def mean(x):return (x*w).sum(2)
    tm=related.mean(3)
    now=observed.mean(3)
    mu=mean(tm)
    d=now.squeeze(2)-mu
    dev=mean((tm-mu[:,:,None]).square()).add(.1).sqrt()
    gap=(tm-now).abs()
    aligned_gap=(related-observed).abs().mean(3)
    lo=related[:,:,:,0]-observed[:,:,:,0]
    hi=related[:,:,:,-1]-observed[:,:,:,-1]
    kernels=[]
    for u in [gap,aligned_gap,lo.abs(),hi.abs()]:
        kernels.extend([mean(torch.exp(-u)),mean(torch.exp(-u*3)),mean(u.clamp_max(6.))/3])
    # Only relative times, effective sample concentration and rival evidence.
    vals=torch.stack([d.clamp(-6,6)/3,d.abs().clamp_max(6)/3,
        (d.abs()/dev).clamp_max(5)/3,dev/2,sim.amax(2),w.square().sum(2),*kernels],2)
    return vals

class Calendar(Reader):
    def __init__(self,arm):
        super().__init__(True)
        self.local=arm=='local_era'
        self.calibrate=nn.Sequential(nn.Linear(37,24),nn.SiLU(),nn.Linear(24,12),
                                     nn.SiLU(),nn.Linear(12,1,bias=False))
        nn.init.zeros_(self.calibrate[-1].weight)
    def forward(self,data,q,p,prior,known,drop=False):
        x=density(data,q,p,self.local)
        rivals=(x*prior.softmax(1)[:,:,None]).sum(1,keepdim=True)
        effect=self.calibrate(torch.cat([x,x-rivals,known[:,:,None].float()],2)).squeeze(2)
        # Let the contextual attention compete on the new posterior, preserving
        # the same product order at the interface and the true boundary inside.
        z=prior+effect
        order=z.argsort(1,descending=True)
        take=lambda t:t.gather(1,order)
        final=super().forward(data,q,take(p),take(z),take(known),drop)
        return final.gather(1,order.argsort(1))
    def auxiliary(self,y):return 0.

def run(outer):
    if all((D/f'{a}{i}.npz').exists() for i in outer for a in ARMS):return
    torch.set_num_threads(2)
    data=Inputs()
    install(data)
    for i in outer:
        data.outer=i
        x=training(i)[1] if i<4 else source(RACE,'train')
        for arm in ARMS:fit(i,data,arm,x,Calendar)

if __name__=='__main__':
    with threadpool_limits(2):run(range(4))
