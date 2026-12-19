"""Distinguish the advertised identity of similar substitutes from broad
descriptive relevance. All candidates are from the omitted reader's natural 50.
"""
import torch
import numpy as np
from torch import nn
from torch.nn.functional import normalize
from aspect_title import read_title,verified,threadpool_limits
from relation_network import Neighborhood,attach,training,Inputs,fit,D,source,RACE

TRIALS=['body_duel','title_duel']

def start():
    verified()
    x=Inputs()
    attach(x)
    titles=torch.as_tensor(read_title(),device='cuda')
    x.titles=normalize(titles-titles.mean(0),dim=1).half()
    return x

@torch.no_grad()
def witnesses(x,q,p,prior,known,heading):
    d=x.listing[p]
    a=x.titles[p] if heading else d
    views=torch.cat([x.individual[q],x.history[q,None]],1)
    def sim(x,y):return (x@y.transpose(1,2)).float()
    # Both runs see the same hard competitors. Use the original broad
    # descriptions for this selection, irrespective of the treatment.
    gram=sim(d,d)
    same=known[:,:,None]==known[:,None]
    self_edge=torch.eye(p.shape[1],device=p.device,dtype=torch.bool)
    possible=same&~self_edge
    logw=gram*12+torch.log_softmax(prior,1)[:,None,:].clamp_min(-6.)
    logw=logw.masked_fill(~possible,-1.e4)
    w=logw.softmax(2)*possible
    text=sim(d,views)
    short=sim(a,views)
    # Project each vote onto a difference between competing products.
    # This is a signed distance to the pair bisector on the cosine sphere.
    def relative(v,inner):
        dist=(2-2*inner).clamp_min(.04).sqrt()
        delta=(v[:,:,None]-v[:,None,:])/dist.unsqueeze(3)
        mean=(w.unsqueeze(3)*delta).sum(2)
        spread=(w.unsqueeze(3)*(delta-mean[:,:,None]).square()).sum(2).sqrt()
        return mean,spread
    title_margin,std=relative(short,sim(a,a))
    body_margin,_=relative(text,gram)
    vote=torch.stack([short,text,short-text,title_margin,body_margin,
                    title_margin-body_margin,std],3)
    context=torch.stack([known.float(),(gram*w).sum(2),
                        ((a*d).sum(2).float()),w.square().sum(2).sqrt(),
                        (prior-(w@prior.unsqueeze(2)).squeeze(2)).clamp(-5.,5.)/3],2)
    return 5*vote,context,logw,same

class Substitute(Neighborhood):
    def __init__(self,name):
        super().__init__('community')
        assert name in TRIALS
        self.heading=name=='title_duel'
        self.account=nn.Sequential(nn.Linear(7,20),nn.SiLU(),nn.Linear(20,10),nn.SiLU())
        self.resolve=nn.Sequential(nn.Linear(45,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.resolve[-1].weight)

    def forward(self,data,q,p,prior,known,drop=False):
        votes,context,self.rivals,self.same=witnesses(data,q,p,prior,known,self.heading)
        w=self.account(votes)
        single=w[:,:,:5]
        inp=torch.cat([single.mean(2),single.amax(2),single.amin(2),w[:,:,5],context],2)
        self.direct=self.resolve(inp).squeeze(2)
        adjusted=prior+self.direct
        # Retain posterior mass for each reference state, with free item competition inside it.
        for group in [known,~known]:
            def logz(s):return s.masked_fill(~group,-1.e4).logsumexp(1,keepdim=True)
            adjusted=torch.where(group,adjusted+logz(prior)-logz(adjusted),adjusted)
        return super().forward(data,q,p,adjusted,known,drop)

    def auxiliary(self,y):
        # Targets restrict the *loss only*. The hard distribution is computed
        # for every item in forward. No target identity is exposed at inference.
        ix=torch.arange(len(y),device=y.device)
        weight=self.rivals[ix,y].softmax(1)
        wrong=(torch.arange(self.direct.shape[1],device=y.device)[None,:]!=y[:,None])
        pair=self.direct[ix,y,None]-self.direct
        return .25*(weight*wrong*self.same[ix,y]*nn.functional.softplus(-pair)).sum(1).mean()

def run(outer):
    if all((D/f'{name}{i}.npz').exists() for name in TRIALS for i in outer):return
    torch.set_num_threads(2)
    x=start()
    for i in outer:
        x.outer=i
        batch=training(i)[1] if i<4 else source(RACE,'train')
        for name in TRIALS:fit(i,x,name,batch,Substitute)

if __name__=='__main__':
    with threadpool_limits(2):run(range(4))
