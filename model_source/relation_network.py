"""Predict how much better a listing is explained in the language of its buyers
than in the language of catalog neighbors. A single request is the only context.
"""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from relation_memory import target,check,pools,put,embeddings
from nest_calendar import Calendar,Inputs,install
from nest_replay import training
from scope_fit import D,design,threadpool_limits,fit,source,RACE

ARMS=['unlinked','community']

def attach(data):
    install(data)
    refs=[];strength=[]
    for omit in pools():
        z=np.load(target(omit))
        check(omit,z['ids'],z['control'],z['sim'])
        refs.append(np.stack([z['control'],z['ids']]))
        strength.append(z['sim'])
    data.peers=put(np.stack(refs,1))
    data.affinity=put(np.stack(strength))
    d,x,w=embeddings()
    g,f,tr,b,h=design()
    data.customer=normalize(w.mean(1)).half()
    data.history=x.half()
    data.individual=w.half()
    data.listing=d.half()
    data.donor_catalog=d[g[:len(w)]].half()

@torch.no_grad()
def family(data,q,p,real):
    block=data.schemes[data.outer,q].long()[:,None]
    members=data.peers[int(real),block,p].long()
    canonical=data.peers[1,block,p].long()
    strength=data.affinity[block,p]
    w=strength.clamp_min(0.).square()
    w=w/w.sum(2,keepdim=True).clamp_min(.0001)
    doc=data.listing[p]
    items=data.donor_catalog[canonical]
    profiles=data.customer[members]
    queries=data.individual[q,None]
    def pool(e):
        return (w.half().unsqueeze(2)@e).squeeze(2)
    def cos(a,b):return (a*b).sum(-1).float()
    def score(x):return (queries@x.transpose(-1,-2)).float()
    source=pool(items); buyers=pool(profiles)
    s=score(profiles);base=score(items)
    score_mean=(s*w[:,:,None]).sum(3)
    target_mean=(base*w[:,:,None]).sum(3)
    direct=cos(queries,doc[:,:,None])
    c=normalize(buyers,dim=-1)
    d=normalize(source,dim=-1)
    transported=normalize(doc+buyers-source,dim=-1)
    per=torch.stack([direct,cos(queries,c[:,:,None]),cos(queries,d[:,:,None]),
        cos(queries,transported[:,:,None]),score_mean,target_mean,s.amax(3),
        base.amax(3),s.std(3),(s-base).amax(3),score_mean-target_mean],3)
    del items,profiles
    hist=normalize(pool(data.history[members]),dim=-1)
    summary=torch.stack([cos(data.customer[q,None],c),cos(data.history[q,None],hist),
           cos(data.customer[q,None],d),cos(data.history[q,None],d),cos(c,d),
           buyers.float().norm(dim=-1),source.float().norm(dim=-1),strength.amax(2),w.square().sum(2)],2)
    return per*4,summary*3

class Neighborhood(Calendar):
    def __init__(self,name):
        super().__init__('local_era')
        self.aligned=name=='community'
        self.witness=nn.Sequential(nn.Linear(22,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.buyer=nn.Sequential(nn.Linear(55,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.buyer[-1].weight)
    def forward(self,data,q,p,prior,known,drop=False):
        per,summary=family(data,q,p,self.aligned)
        # Contrast each witness and each bundle against the same plausible alternatives.
        def compare(x):
            shape=(*prior.shape,*([1]*(x.ndim-2)))
            center=(prior.softmax(1).reshape(shape)*x).sum(1,keepdim=True)
            return torch.cat([x,x-center],-1)
        t=self.witness(compare(per))
        learned=torch.cat([t.mean(2),t.amax(2),t.amin(2),compare(summary),known[:,:,None].float()],2)
        update=self.buyer(learned).squeeze(2)
        return super().forward(data,q,p,prior+update,known,drop)

def run(outer):
    if all((D/f'{a}{i}.npz').exists() for a in ARMS for i in outer):return
    torch.set_num_threads(2)
    data=Inputs()
    attach(data)
    for i in outer:
        data.outer=i
        records=training(i)[1] if i<4 else source(RACE,'train')
        for arm in ARMS:fit(i,data,arm,records,Neighborhood)
if __name__=='__main__':
    with threadpool_limits(2):run(range(4))
