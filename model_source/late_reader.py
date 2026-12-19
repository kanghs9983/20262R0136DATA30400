"""Re-open two actual attention blocks. No tuned state, centering or corpus
statistic shared across the four held groups. Catalog stays a fixed target."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from late_states import ROOT,D,DEPTH,design,read,verify,parts,batches,decode,suffix,sha
from graph_inputs import CAT,origin

class Residual(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original
        self.a=nn.Linear(1024,16,bias=False,device='cuda')
        self.b=nn.Linear(16,1024,bias=False,device='cuda')
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.original(x)+self.b(self.a(x.float())).to(x.dtype)

def reader():
    import e5_v1_index as v1
    net=v1.model(verify())
    layers=net.encoder.layer[DEPTH:]
    for mod in layers:
        a=mod.attention.self
        a.query=Residual(a.query)
        a.value=Residual(a.value)
    assert sum(x.numel() for x in layers.parameters() if x.requires_grad)==131072
    return layers.eval()

def trainable(net):
    return {k:p for k,p in net.named_parameters() if p.requires_grad}

def cuda(x):
    return torch.as_tensor(x,device='cuda')

def represent(v,center):
    return F.normalize(F.normalize(v.reshape(-1,5,1024)-center,dim=-1).mean(1))

class Corpus:
    def __init__(self):
        g,f,tr,_,_=design()
        donors=np.flatnonzero(f==0)
        assert not np.intersect1d(g[donors],g[tr]).size
        self.proof=origin()[:2]
        self.center=cuda(read()[0][donors].mean((0,1)))
        self.catalog=F.normalize(cuda(np.load(CAT)).float().mean(1)).half()
        assert self.catalog.shape==(50000,1024)
        _,ln,order,key=parts(tr)
        self.proof.append(key)
        self.loc=np.full(len(f),-1,'i')
        self.loc[tr]=np.arange(len(tr))
        self.ln=ln
        self.ptr=np.empty_like(ln)
        self.ptr[order]=np.cumsum(ln[order])-ln[order]
        self.x=np.empty((ln.sum(),1024),np.int8)
        self.s=np.empty((ln.sum(),16),np.float16)
        base=np.empty((len(ln),1024),'f')
        self.setup=self.peak=0.
        for dst,ix in batches(order):
            self.proof.append(sha(dst))
            with np.load(dst) as z:
                assert z['key']==key and np.array_equal(z['ix'],ix)
                sl=slice(self.ptr[ix[0]],self.ptr[ix[-1]]+ln[ix[-1]])
                self.s[sl],self.x[sl]=z['scale'],z['x']
                base[ix]=z['pool']
                self.setup+=float(z['seconds'])
                self.peak=max(self.peak,float(z['peak']))
        self.anchor=cuda(base)
        self.initial=represent(self.anchor,self.center)
    def readout(self,net,q,check=False,fixed=False,individual=False):
        n=len(q)
        if fixed:
            assert 0<n<=12
            q=np.pad(q,(0,12-n),mode='edge')
        loc=self.loc[q]
        assert loc.min()>=0
        ix=(loc[:,None]*5+np.arange(5)).ravel()
        ln=self.ln[ix]
        pad=np.arange(96 if fixed else ln.max())[None,:]
        valid=pad<ln[:,None]
        where=(self.ptr[ix,None]+pad)[valid]
        live=cuda(valid)
        x=torch.zeros((*live.shape,1024),device='cuda',dtype=torch.half)
        x[live]=decode(cuda(self.x[where]),cuda(self.s[where]))
        y=suffix(net,x,live)
        if check:
            assert (F.cosine_similarity(y,self.anchor[ix])>.99999).all()
        if individual:
            before=F.normalize(self.anchor[ix]-self.center)
            after=F.normalize(y-self.center)
            return before.reshape(-1,5,1024)[:n],after.reshape(-1,5,1024)[:n]
        return (represent(y,self.center)-self.initial[loc])[:n]

def evidence(catalog,p,step):
    # Only the *change* in support from attention, never original E5 similarity twice.
    return 32*torch.bmm(catalog[p].float(),step.unsqueeze(2)).squeeze(2)
