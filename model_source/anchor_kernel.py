"""Predict plausible high-ranking surrogates of an unknown product.
A candidate with many near substitutes must explain the five anchors
relative to its own catalog neighborhood. The matched reverse control
instead evaluates each candidate in the anchor's neighborhood."""
import numpy as np
import torch
from torch import nn
from slate_gnn import Comparison
from deep_records import reader
from support_neighborhood import CACHE,AUDIT,sha,read

class Geometry:
    def __init__(self):
        self.base=reader()
        assert sha(CACHE)==read(AUDIT)['index']
        self.ids=np.load(CACHE)['nn']
        hot=torch.tensor(self.ids,device='cuda').long()
        self.keys,order=(hot+torch.arange(50000,device='cuda')[:,None]*50000).flatten().sort()
        self.ranks=((order%100)+1).float()
        self.test=True
    def rank(self,left,right):
        target=left*50000+right
        at=torch.searchsorted(self.keys,target).clamp(max=len(self.keys)-1)
        return torch.where(self.keys[at]==target,self.ranks[at],101.)
    @torch.no_grad()
    def panel(self,q,p,k,s):
        common,edges,other=self.base.panel(q,p,k,s)
        value,cold,x=common
        doc=torch.as_tensor(p,device='cuda').long()
        # One extra neighbor for leave-one-out. Every document sees exactly
        # five different anchors and none can extract its own presence.
        top=value.argsort(dim=1,descending=True,stable=True)[:,:6]
        h=doc.gather(1,top)
        off=h[:,None,:]!=doc[:,:,None]
        loc=torch.arange(6,device='cuda').expand_as(off).masked_fill(~off,7)
        use=loc.sort(2).values[:,:,:5]
        nx=h[:,None,:].expand_as(off).gather(2,use)
        assert (nx!=doc[:,:,None]).all()
        emb=self.base.catalog
        cross=(emb[doc].transpose(1,2)@emb[h].transpose(1,2).transpose(2,3)).float()
        cross=cross.transpose(1,2).transpose(2,3).gather(2,use[...,None].expand(-1,-1,-1,2))
        warm=(~cold.gather(1,top))[:,None,:].expand_as(off).gather(2,use)
        a=value.gather(1,top)[:,None,:].expand_as(off).gather(2,use)
        context=(a-a[:,:,:1]).clamp(-12,0)/4
        diff=(a-value[:,:,None]).clamp(-9,9)/3
        away=self.rank(nx,doc[:,:,None])
        into=self.rank(doc[:,:,None],nx)
        if self.test:
            self.test=False
            # Verify the two directions against literal catalog rows.
            for src,dst,rk in [(nx,doc[:,:,None],away),(doc[:,:,None],nx,into)]:
                loc=src[:1].cpu().numpy()
                tgt=dst[:1].cpu().numpy()
                ok=self.ids[loc]==tgt[...,None]
                assert np.array_equal(np.where(ok.any(-1),ok.argmax(-1)+1,101),rk[:1].cpu().numpy())
        raw=torch.stack([warm,context,diff,away,into],3)
        bundle=torch.cat([cross,raw],3).half()
        return common,(*edges,bundle),other

class Kernel(Comparison):
    def __init__(self,mu,std,direction):
        super().__init__(mu,std)
        self.direction=direction
        self.vote=nn.Sequential(nn.Linear(9,16),nn.SiLU(),nn.Linear(16,8),nn.SiLU())
        self.emit=nn.Sequential(nn.Linear(16,12),nn.SiLU(),nn.Linear(12,1,bias=False))
        nn.init.zeros_(self.emit[-1].weight)
    def add(self,field,r):
        # The first five values include raw passage and title cosines.
        sim=field[:,:,:,:2]
        extra=torch.stack([sim.mean(-1).square(),torch.log(101./r)/4.61512,
                           r<=10,r<=100],3)
        h=self.vote(torch.cat([field[:,:,:,:5],extra],3))
        return self.emit(torch.cat([h.mean(2),h.amax(2)],-1)).squeeze(-1)
    def forward(self,s,live,x,ix,valid,attr,field,arm):
        base=super().forward(s,live,x,ix,valid,attr,arm)
        f=field.float()
        delta=self.add(f,f[:,:,:,self.direction])
        return base+delta.masked_fill(~live,0.)
