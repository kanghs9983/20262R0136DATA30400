"""Common competitor vs independently resampled competitors.

For each claimant i use its eight witnesses, checked against the entire
lexical posting list of each other cold document. The distribution of
unexplained counts is a sufficient statistic for the chance that a single
document covers a randomly retained subset. Null draws a new recipient for
each witness. The null has the exact same per-witness support probabilities.
"""
import numpy as np
import torch
from torch import nn
from support_signal import Index
from duel_relay_net import Hybrid,Jury

def distributions(m,live,pop,bits):
    # m = claimant x recipient bit masks, self included, warm recipients
    # excluded. No model probability can make an item vote for itself more.
    covered=m.diagonal(dim1=1,dim2=2)
    # A column outside the list is assigned zero contribution.
    count=live.sum(1)[:,None,None].float()
    hist=torch.zeros((*live.shape,256),device=m.device)
    hist.scatter_add_(2,m.long(),live[:,None,:].expand_as(m).float())
    hit=(hist@bits)/count
    missing=(bits[covered.long()]-hit).clamp(0,1)
    dp=torch.ones_like(missing[:,:,:1])
    for i in range(8):
        v=missing[:,:,i:i+1]
        dp=torch.nn.functional.pad(dp*(1-v),(0,1))+torch.nn.functional.pad(dp*v,(1,0))
    # Same count law under observed joint occurrence. Warm claimants
    # have no terms and both laws reduce to a unit mass at zero.
    miss=pop[(covered[:,:,None]^m).long()]
    actual=torch.zeros_like(dp)
    actual.scatter_add_(2,miss,live[:,None,:].expand_as(m).float())
    return torch.stack([dp,actual/count],2)

def check_law(d,m,live,bits):
    torch.testing.assert_close(d.sum(-1),torch.ones_like(d[:,:,:,0]),atol=2e-6,rtol=1e-6)
    degree=torch.arange(9,device=m.device).float()
    a,b=(d@degree).unbind(-1)
    torch.testing.assert_close(a,b,atol=3e-6,rtol=1e-6)
    # Enumerate the full result for a real row; also test exact invariance
    # to any permutation of the receiver columns and claimant rows.
    j=int(torch.where(live[0])[0][0])
    tokens=bits[m[0,j,live[0]].long()]
    terms=bits[m[0,j,j].long()]
    direct=((bits*terms)@(1-tokens).T==0).float().mean()
    torch.testing.assert_close(d[0,j,1]@(.5**degree),direct,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(d[0,j,0]@(.5**degree),(1-.5*(terms-tokens.mean(0))).prod(),rtol=1e-5,atol=1e-6)
    rev=distributions(m.flip(1,2),live.flip(1),bits.sum(1).long(),bits).flip(1)
    torch.testing.assert_close(rev,d,rtol=1e-5,atol=1e-6)

class Field(Hybrid):
    def __init__(self):
        super().__init__()
        self.index=Index()
        a=self.index
        assert np.array_equal(a.keys,self.base.keys)
        self.bits=torch.as_tensor(a.bits,device='cuda')
        self.pop=self.bits.sum(1).long()
        self.verify=True
    def panel(self,q,p,k,s):
        common,edge,other=super().panel(q,p,k,s)
        m,label=self.index.extract(q,p,k)
        assert np.array_equal(label,edge[3][:,:,:,:4].cpu().numpy())
        mask=torch.as_tensor(m,device='cuda')
        d=distributions(mask,common[1],self.pop,self.bits)
        if self.verify:
            check_law(d,mask,common[1],self.bits)
            self.verify=False
        return common,(*edge,d),other

class Certificate(Jury):
    def __init__(self,mu,std,joint):
        super().__init__(mu,std,True)
        self.joint=joint
        self.register_buffer('degree',torch.arange(9).float())
        # Separate conditionally relevant observations from generic ones.
        # Both laws use the same query-local conditioning information.
        self.probe=nn.Sequential(nn.Linear(28,24),nn.SiLU(),nn.Linear(24,3))
        nn.init.zeros_(self.probe[-1].weight)
        nn.init.zeros_(self.probe[-1].bias)

    def modes(self,s,live,x,ix,valid,attr,record,law):
        raw=super().forward(s,live,x,ix,valid,attr,record,'graph_mlp')
        h=self.encoder(((x-self.mu)/self.std).clamp(-5,5))
        idf,code,field,phrase,_=record.unbind(-1)
        n=((code[...,None]&self.bit)>0).sum(-1)
        stats=torch.stack([(idf>0).float().mean(2),idf.float().mean(2)/110,
                           (n>=2).float().mean(2),phrase.float().mean(2)],2)
        r,a,b=self.probe(torch.cat([h.mean(2),h.amax(2),stats],2)).unbind(-1)
        # Marginal and observed detectors have identical parameters. At
        # init both return the prior, and each witness has retention 1/2.
        pgf=(1-r.sigmoid()).clamp_min(.01)[:,:,None]**self.degree
        surprise=-(law@pgf[:,:,:,None]).squeeze(-1).clamp_min(1e-9).log()
        independent,observed=surprise.unbind(2)
        adjusted=raw+a*independent
        null=adjusted+b*independent
        actual=adjusted+b*observed
        return torch.stack([null,actual]).masked_fill(~live[None],0)+s.masked_fill(live,0)[None]

    def forward(self,s,live,x,ix,valid,attr,record,law,arm):
        return self.modes(s,live,x,ix,valid,attr,record,law)[int(self.joint)]
