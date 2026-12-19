"""Direct competition against the complete reference memory. Fit only on
a separate donor set. At application time the probe itself and the other
view's review slots are never available as reference-side features."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize,cross_entropy
from bridge_embed import read,R,N,save,threadpool_limits
from identity_control import verified
from strong_bank import D as BANK,design,sha
from local_history import SLOTS,inputs
from setwise_train import pace
from reader_ceiling import D as ROOT,V
from coupled_fit import commit

D=ROOT/'memory'
D.mkdir(exist_ok=True)
FIT=D/'training.npz'
SEED=304901
ARMS=['centroid','geometry','joint']
WIDTH=300

def manifest():
    return [sha(R/'v332_family/local.npz'),sha(R/'domain_bridge/tokens.npz'),
            sha(R/'v257_local_index/layout.npz')]

class Inputs:
    def __init__(self):
        self.revision=verified()
        g,f,tr,b,h=design()
        self.train=np.flatnonzero(f==0)
        assert len(self.train)==3840 and not np.intersect1d(g[tr],g[self.train]).size
        # Check both the time units and duplicate flags against supplied data.
        ids,m,hashes=inputs()
        src=np.load(R/'v332_family/local.npz')
        assert np.array_equal(ids[:N],g[:N]) and np.array_equal(m[:N],src['meta'][:N])
        assert np.array_equal(hashes[:N],src['digest'][:N])
        x=read()[0]
        x-=x[self.train].mean((0,1))
        self.x=normalize(torch.as_tensor(x,device='cuda'),dim=2).half()
        self.meta=torch.as_tensor(m[:N],device='cuda')
        self.digest=torch.as_tensor(hashes[:N].view('i8'),device='cuda')
        self.center=self.meta[self.train].mean((0,1))
        self.scale=self.meta[self.train].std((0,1)).clamp_min(.1)

    def side(self,q,slot):
        m=torch.as_tensor(slot,device='cuda')
        i=torch.as_tensor(q,device='cuda',dtype=torch.long)[:,None]
        x=self.x[i,m]
        aux=self.meta[i,m]
        date=aux[:,:,0]
        spans=date.amax(1)-date.amin(1)
        vec=x.float().mean(1)
        concentration=vec.norm(dim=1)
        inner=(x.float()*vec[:,None]).sum(2)
        return (x,normalize(vec,dim=1).half(),concentration,inner,date,
                spans,((aux-self.center)/self.scale).mean(1),self.digest[i,m])

def stats(left,right):
    a,center_a,ca,ca_row,t,st,u,token=left
    b,center_b,cb,cb_row,r,sr,v,other=right
    n,m=len(a),len(b)
    centroid=(center_a@center_b.T).float()
    together=(a.flatten(0,1)@b.flatten(0,1).T).view(n,2,m,3).transpose(1,2).float()
    # A generic review is less informative than a direction supported by
    # other reviewers, within and across the two disjoint sets.
    ua=together.mean(3)
    vb=together.mean(2)
    wa=ca_row.softmax(1)
    wb=cb_row.softmax(1)
    match=(ua*wa[:,None]).sum(2)+(vb*wb[None]).sum(2)
    A=ca[:,None].expand(n,m)
    B=cb[None].expand(n,m)
    x=[centroid*4,together.mean((2,3))*5,together.amax((2,3))*4,
       together.amin((2,3))*4,together.amax(3).amin(2)*4,together.amax(2).amin(2)*4,
       ua.amin(2)*4,vb.amin(2)*4,match*3,A*5-3.5,B*5-3.,
       (centroid-A*B)*5,(ua.amax(2)-ua.amin(2))*4]
    dt=(t[:,None,:,None]-r[None,:,None,:]).abs()
    cross=dt.amax((2,3))
    full=torch.maximum(torch.maximum(st[:,None],sr[None]),cross)
    nearest=dt.amin(3)
    # Cost of pooling two samples under a single product lifetime.
    z=[torch.log1p(cross)-6,torch.log1p(dt.amin((2,3)))-4,
       torch.log1p(nearest).mean(2)-5,torch.log1p(dt.amin(2)).mean(2)-5,
       torch.log((full+30.)/(st[:,None]+30.)),torch.log((full+30.)/(sr[None]+30.)),
       (t.mean(1)[:,None]-r.mean(1)[None])/365.]
    z.extend((u[:,None]-v[None]).abs().unbind(2))
    # Digests are used only to disallow duplicated evidence.
    invalid=(token[:,None,:,None]==other[None,:,None,:]).any((2,3))
    return centroid,torch.stack(x,2),torch.stack(z,2),invalid

class Density(nn.Module):
    def __init__(self,marked):
        super().__init__()
        self.marked=marked
        self.m=nn.Sequential(nn.Linear(24,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),
                             nn.Linear(12,1,bias=False))
        nn.init.zeros_(self.m[-1].weight)

    def forward(self,a,x,z):
        features=torch.cat([x,z if self.marked else torch.zeros_like(z)],2)
        with torch.autocast('cuda',dtype=torch.float16):
            change=self.m(features).squeeze(2)
        return a*20+change.float()

def train(data):
    if FIT.exists():
        a=np.load(FIT)
        assert a['source'].tolist()==manifest() and np.array_equal(a['rows'],data.train)
        assert a['model']==sha(FIT.with_suffix('.pt'))
        return
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    net=nn.ModuleList([Density(False),Density(True)]).cuda()
    net[1].load_state_dict(net[0].state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.02,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    rng=np.random.default_rng(SEED)
    rows=data.train
    hist=[]
    # Sample disjoint probes independently from the ten possible splits.
    for epoch in range(5):
        # Row-wise slot assignments are independent of the product order.
        split=np.asarray([rng.permutation(5) for _ in range(len(rows))])
        left=split[:,:2]
        right=split[:,2:]
        assert (np.sort(np.c_[left,right],1)==np.arange(5)).all()
        bank=rng.permutation(len(rows))
        query=data.side(rows,left)
        memory=data.side(rows[bank],right[bank])
        target=torch.as_tensor(bank.argsort(),device='cuda',dtype=torch.long)
        total=torch.zeros(2,device='cuda')
        for ix in rng.permutation(len(rows)).reshape(-1,48):
            opt.zero_grad(set_to_none=True)
            a,x,z,bad=stats(tuple(u[ix] for u in query),memory)
            assert not bad.gather(1,target[ix,None]).any()
            loss=torch.stack([cross_entropy(m(a,x,z).masked_fill(bad,-1.e5),target[ix]) for m in net])
            scaler.scale(loss.sum()).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            scaler.step(opt)
            scaler.update()
            total+=loss.detach()*len(ix)
        hist.append((total/len(rows)).tolist())
        assert np.isfinite(hist[-1]).all()
        print('epoch',epoch+1,'full memory NLL',np.round(hist[-1],4),flush=True)
        pace()
    cp=FIT.with_suffix('.pt')
    if cp.exists():
        old=torch.load(cp,map_location='cpu',weights_only=True)
        for k,v in net.state_dict().items():torch.testing.assert_close(v.cpu(),old[k])
    else:torch.save(net.state_dict(),cp)
    save(FIT,source=manifest(),model=sha(cp),rows=rows,history=hist,
         seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):train(Inputs())
