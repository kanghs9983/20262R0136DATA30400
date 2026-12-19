"""Review-aligned competitor edges. Keep the original slate and reference seats.
The symmetric gate sees both nodes and catalog proximity. The message itself
is antisymmetric, so a shared observation cannot favor both endpoints.
"""
import torch
from torch import nn
from torch.nn import functional as F

DEG=4
ARMS=['mlp','rewired','unaligned','graph_mlp']

def endpoints(d,live):
    # d is catalog cosine for two fields. Self loops and warm vertices
    # are forbidden, including when fewer than five nodes are eligible.
    n=d.shape[1]
    allow=live[:,None,:]&live[:,:,None]&~torch.eye(n,dtype=torch.bool,device=d.device)
    w=d.mean(-1).masked_fill(~allow,-9.)
    ix=w.topk(DEG,2).indices
    valid=allow.gather(2,ix)
    attr=d.gather(2,ix[...,None].expand(-1,-1,-1,2))
    return ix,valid,attr

def reconnect(s,live,d):
    # Conjugate the graph by a fixed permutation of active score ranks.
    # No query index or product identity used. Keep the edge multiset.
    seq=torch.rand(s.shape[1],generator=torch.Generator().manual_seed(304736)).to(s.device)
    order=s.masked_fill(~live,-1.e6).argsort(1,descending=True)
    good=live.gather(1,order)
    perm=seq[None,:].expand_as(s).masked_fill(~good,2.).argsort(1)
    shuffled=order.gather(1,perm).gather(1,order.argsort(1))
    b=torch.arange(len(s),device=s.device)
    return d[b[:,None,None],shuffled[:,:,None],shuffled[:,None,:]]

def features(x,s,live):
    # Same global summaries in all arms. Local competition enters only
    # through the graph. Reliabilities are per review, not per request.
    z=s.masked_fill(~live,-1.e5)
    w=z.softmax(1)*live
    center=(x*w[:,:,None,None]).sum(1,keepdim=True)
    gap=s-s.topk(10,1).values[:,-1:]
    node=torch.stack([gap,z.log_softmax(1)],2)
    feat=torch.cat([x,x-center,node[:,:,None,:].expand(-1,-1,5,-1)],3)
    return feat.masked_fill(~live[:,:,None,None],0.)

class Comparison(nn.Module):
    def __init__(self,mu,std):
        super().__init__()
        self.register_buffer('mu',mu)
        self.register_buffer('std',std)
        self.encoder=nn.Sequential(nn.Linear(len(mu),24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.point=nn.Sequential(nn.Linear(24,24),nn.SiLU(),nn.Linear(24,1,bias=False))
        self.gate=nn.Sequential(nn.Linear(26,20),nn.SiLU(),nn.Linear(20,12),nn.Sigmoid())
        self.message=nn.Linear(12,1,bias=False)
        nn.init.zeros_(self.point[-1].weight)
        nn.init.zeros_(self.message.weight)

    def forward(self,s,live,x,ix,valid,attr,arm):
        h=self.encoder(((x-self.mu)/self.std).clamp(-5,5))
        node=torch.cat([h.mean(2),h.amax(2)],2)
        delta=self.point(node).squeeze(-1)
        if arm!='mlp':
            b=torch.arange(len(h),device=h.device)[:,None,None]
            peer=h[b,ix]
            if arm=='unaligned':peer=peer.roll(2,dims=3)
            us=h.unsqueeze(2)
            overlap=attr.unsqueeze(3).expand(-1,-1,-1,5,-1)
            gate=self.gate(torch.cat([(us+peer)*.5,(us-peer).abs(),overlap],4))
            message=self.message((us-peer)*gate).squeeze(-1).mean(-1)
            message=message.masked_fill(~valid,0.)
            # Every outgoing change is charged to its actual competitor.
            # Normalize by total incident count to prevent hub effects.
            target=ix.flatten(1)
            def incoming(values):
                return torch.zeros_like(s).scatter_add(1,target,values.flatten(1))
            degree=valid.sum(2)+incoming(valid.float())
            scale=degree[:,:,None]+degree[b,ix]
            change=2*message/scale.clamp_min(1.)
            delta=delta+change.sum(2)-incoming(change)
        return s+delta.masked_fill(~live,0.)
