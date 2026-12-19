"""Exchange review-conditioned lexical challenges over the 300-item GNN.
One branch supplies the words without the opponent incidence mask.
"""
import numpy as np
import torch
from torch import nn
from duel_relay_words import D,EDGES,inputs,sha,WIDTH
from deep_records import reader
from graph_inputs import key
from slate_gnn import Comparison,DEG

ARMS=['claim','duel']
class Hybrid:
    def __init__(self):
        self.base=reader()
        a=np.load(EDGES)
        assert a['inputs'].tolist()==inputs()
        assert np.array_equal(a['keys'],self.base.keys)
        self.data=a['score']
        self.terms=a['term']
        ptr=a['ptr']
        ids=a['ids']
        self.span=int(ids.max())+2
        arr=np.repeat(np.arange(len(ptr)-1,dtype='i8'),np.diff(ptr))*self.span+ids
        assert (np.diff(arr)>0).all() and len(arr)==ptr[-1]
        self.post=torch.from_numpy(arr).cuda()
        self.test=True

    def panel(self,q,p,k,s):
        common,edges,other=self.base.panel(q,p,k,s)
        ix,valid,attr=edges
        rows=np.zeros(p.shape,'i8')
        rows[~k]=np.searchsorted(self.base.keys,key(q,p)[~k])
        token=torch.from_numpy(self.terms[rows]).cuda()
        label=torch.from_numpy(self.data[rows]).cuda()
        label[~common[1]]=0
        row=torch.from_numpy(rows).cuda()
        dest=row.gather(1,ix.flatten(1)).view_as(ix)
        probe=dest[...,None]*self.span+token[:,:,None,:]
        n=torch.searchsorted(self.post,probe)
        present=self.post[n.clamp_max(len(self.post)-1)]==probe
        # A truncated top-eight rival must still defend matching evidence
        # further down its list. Every test is local to this particular pair.
        missing=valid[...,None]&~present&(label[:,:,None,:,0]!=0)
        flags=(missing*(1<<torch.arange(DEG,device='cuda'))[None,None,:,None]).sum(-2)
        assert flags.shape==token.shape
        record=torch.cat([label,flags[...,None].byte()],-1)
        if self.test:
            self.test=False
            di=dest[:1].cpu().numpy()
            z=token[:1].cpu().numpy()
            seen=present[:1].cpu().numpy()
            ptr=np.load(EDGES)['ptr']
            for j in np.arange(0,p.shape[1],9):
                for e in range(DEG):
                    i=di[0,j,e]
                    exact=self.post[ptr[i]:ptr[i+1]].cpu().numpy()%self.span
                    assert np.array_equal(seen[0,j,e],np.isin(z[0,j],exact))
        return common,(*edges,record),other

class Jury(Comparison):
    def __init__(self,mu,std,paired):
        super().__init__(mu,std)
        self.paired=paired
        # Use the same base and initialization for both arms. Word
        # messages start at zero. Do not disturb CUDA shuffling.
        self.word=nn.Sequential(nn.Linear(18,20),nn.SiLU(),nn.Linear(20,8),nn.SiLU())
        self.debate=nn.Sequential(nn.Linear(8+2+2,12),nn.SiLU(),nn.Linear(12,1,bias=False))
        nn.init.zeros_(self.debate[-1].weight)
        self.register_buffer('bit',torch.tensor([1,2,4,8,16],dtype=torch.uint8))

    def forward(self,s,live,x,ix,valid,attr,record,arm):
        base=super().forward(s,live,x,ix,valid,attr,arm)
        h=self.encoder(((x-self.mu)/self.std).clamp(-5,5))
        idf,code,field,phrase,flags=record.unbind(-1)
        reviewers=((code[...,None]&self.bit)>0).float()
        count=reviewers.sum(-1,keepdim=True)
        context=(reviewers@h)/count.clamp_min(1)
        profile=torch.stack([idf.float()/110,(count.squeeze(-1)-1)/2,
                              (field&1)>0,(field&2)>0,(field&12)>0,phrase],-1)
        word=self.word(torch.cat((profile,context),-1))*(idf>0)[...,None]
        if self.paired:
            challenge=((flags[...,None,:]&self.bit[:DEG,None])>0).float()
        else:
            challenge=((idf[...,None,:]>0)&valid[...,None]).float()
        # Only the actual audience of an unsupported claim receives its cost.
        msg=challenge@word
        b=torch.arange(len(s),device=s.device)[:,None,None]
        offset=x[...,0,-2].clamp(-5,5)/3
        src=offset[...,None].expand_as(ix)
        evidence=torch.cat([msg,attr,src[...,None],offset[b,ix][...,None]],-1)
        val=self.debate(evidence).squeeze(-1)
        val=val.masked_fill(~(valid&challenge.any(-1)),0)
        def received(t):
            return torch.zeros_like(s).scatter_add(1,ix.flatten(1),t.flatten(1))
        degree=valid.sum(2)+received(valid.float())
        amount=2*val/(degree[...,None]+degree[b,ix]).clamp_min(1)
        return base+(amount.sum(2)-received(amount)).masked_fill(~live,0)
