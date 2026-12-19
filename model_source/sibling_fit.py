"""Conditional correction using contrasts that eliminate the category intercept.
Warm candidates are never inputs to the buyer translation branch. At output
it redistributes probability inside the cold role, keeping total mass fixed.
"""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from relation_network import Neighborhood,training,fit,source,RACE,D
from aspect_rank import start
from sibling_fields import where,pools,allowed,REV,design,threadpool_limits

ARMS=['sibling_control','sibling_map']
def setup(x):
    g,f,tr,b,h=design()
    maps=[];md=[];mq=[];groups=[];members=[]
    for o in pools():
        a=np.load(where(o))
        assert a['revision']==REV and np.array_equal(a['source'],allowed(o))
        bank=np.zeros(50000,bool);bank[g[a['source']]]=True
        idx=a['group']
        assert not np.intersect1d(g[np.where(idx>=0)[0]],g[a['source']]).size
        maps.append(a['operators']);md.append(a['mx']);mq.append(a['my'])
        groups.append(idx);members.append(bank)
    x.operators=torch.as_tensor(np.stack(maps),device='cuda',dtype=torch.float16)
    x.background=torch.as_tensor(np.stack(md),device='cuda',dtype=torch.float16)
    x.usual=torch.as_tensor(np.stack(mq),device='cuda',dtype=torch.float16)
    x.group=torch.as_tensor(np.stack(groups),device='cuda')
    x.members=np.stack(members)
    x.host_schemes=x.schemes.cpu().numpy()

def check(x,i,record):
    q,p,_,known=record
    row=x.host_schemes[i,q]
    assert row.min()>=0
    assert (x.group.cpu().numpy()[row,q]>=0).all()
    # A missing reference is insufficient proof of exclusion. Test every
    # scored cold candidate against the actual fitting membership.
    assert not x.members[row[:,None],p][~known].any()

@torch.no_grad()
def contrast(data,q,p,cold,aligned):
    t=data.schemes[data.outer,q].long()
    group=data.group[t,q].long()
    buyers=torch.cat([data.individual[q],data.customer[q,None]],1)
    y=buyers-data.usual[t,group][:,None]
    yn=normalize(y,dim=-1,eps=1.e-5)
    values=[]
    control=int(not aligned)
    for j,space in enumerate([data.listing,data.titles]):
        d=space[p]-data.background[t,j,group][:,None]
        d.masked_fill_(~cold[:,:,None],0)
        z=d@data.operators[t,j,control]
        projected=normalize(z,dim=-1,eps=1.e-5)
        def dot(a,b):return (a@b.transpose(1,2)).float()
        values+=[dot(projected,yn)*5,dot(z,y)*15,dot(normalize(d,dim=-1,eps=1.e-5),yn)*5,
                 dot(projected,buyers)*5,z.float().norm(dim=2,keepdim=True).expand(-1,-1,6)*3]
    return torch.stack(values,3)

class FixedEffect(Neighborhood):
    def __init__(self,name):
        super().__init__('community')
        assert name in ARMS
        self.real=name==ARMS[-1]
        self.read=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.update=nn.Sequential(nn.Linear(49,24),nn.SiLU(),nn.Linear(24,1,bias=False))
        nn.init.zeros_(self.update[-1].weight)

    def forward(self,x,q,p,prior,known,drop=False):
        z=super().forward(x,q,p,prior,known,drop)
        cold=~known
        votes=contrast(x,q,p,cold,self.real)
        b=z.detach().masked_fill(known,-1.e4)
        mean=(votes*b.softmax(1)[:,:,None,None]).sum(1,keepdim=True)
        v=self.read(torch.cat([votes,votes-mean],3))
        all_votes=v[:,:,5]
        w=v[:,:,:5]
        diff=(z.detach()-z.detach().topk(10,dim=1).values[:,9:10]).clamp(-8,8)/4.
        h=torch.cat([all_votes,w.mean(2),w.amax(2),w.amin(2),diff[:,:,None]],2)
        delta=self.update(h).squeeze(-1).masked_fill(known,0.)
        def logmass(value):return value.masked_fill(known,-1.e4).logsumexp(1,keepdim=True)
        return torch.where(cold,z+delta+logmass(z)-logmass(z+delta),z)

def run(folds):
    if all((D/f'{k}{i}.npz').exists() for k in ARMS for i in folds):return
    torch.set_num_threads(2)
    x=start()
    setup(x)
    from scope_fit import LINK
    g,f,tr,b,h=design()
    for i in folds:
        x.outer=i
        data=training(i)[1] if i<4 else source(RACE,'train')
        check(x,i,data)
        for root in [RACE,LINK] if i<4 else [RACE]:
            raw=source(root,'train' if i<4 else 'reserve')
            take=b[raw[0]]==i if i<4 else np.ones(len(raw[0]),bool)
            check(x,i,tuple(a[take] for a in raw))
        for arm in ARMS:fit(i,x,arm,data,FixedEffect)

if __name__=='__main__':
    with threadpool_limits(2):run(range(4))
