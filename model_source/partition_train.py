"""Conditional origin of a pair in a five-buyer set. Fit only locally.
Predict ten competing partitions, then use the surprise of the genuine split
as evidence within a slate of competing reference purchases."""
import sys,time,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from foreign_packet import D,MAP,TRANSFER,sha,save,commit,source,design,folds,leaders,pace,threadpool_limits
from partition_tensor import describe
from foreign_fit import LOCK as PRIOR

GPU=D/'partitions.npz'
MODEL=D/'cut_effect.npz'
ARMS=['distance','directed']
TAGS=['combined','integral',*ARMS]

def recover():
    a=dict(np.load(MAP))
    assert a['proof'].tolist()==source()
    z=np.load(GPU)
    assert z['digest']==sha(TRANSFER)==a['packet']
    raw=np.load(TRANSFER)
    x=z['x']
    assert x.shape==(len(raw),10,53) and np.isfinite(x).all()
    sel=np.linspace(0,len(raw)-1,101,dtype=int)
    v=describe(torch.from_numpy(raw[sel])).numpy()
    np.testing.assert_allclose(v,x[sel].astype('f'),atol=.0001,rtol=.0007)
    print('CPU replay',sha(GPU)[:16],float(abs(v-x[sel]).max()),flush=True)
    assert np.array_equal(np.sort(a['restore']),np.arange(len(x)))
    return a,torch.as_tensor(x[a['restore']],device='cuda'),torch.as_tensor(a['correct'],device='cuda',dtype=torch.long)

class Locator(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.dense=nn.Sequential(nn.Linear(106,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.register_buffer('mu',torch.zeros(53))
        self.register_buffer('sd',torch.ones(53))
        self.register_buffer('use',(torch.arange(53)<(35 if arm=='distance' else 53)).float())
        self.strength=nn.Parameter(torch.zeros(()))
    def costs(self,x):
        t=((x.float()-self.mu)/self.sd).clamp(-6,6)*self.use
        z=self.dense(torch.cat((t,t-t.mean(-2,keepdim=True)),dim=-1)).squeeze(-1)
        return -F.log_softmax(z,-1)
    def forward(self,x,c):
        cost=self.costs(x).gather(-1,c.unsqueeze(-1)).squeeze(-1)
        # A genuine five-customer set lacks a purchase boundary.
        return self.strength.sigmoid()*(cost-math.log(10.)),cost

def tensor(x):return torch.as_tensor(x,device='cuda')
def learn(model,x,c,ix,s,y,allowed=None):
    # Normalize over in-fold negatives AND positives. The control is blind
    # to all 18 catalog-conditioned coordinates even at training time.
    ix=tensor(ix).long()
    s=tensor(s).float()
    y=tensor(y)
    valid=torch.ones_like(y) if allowed is None else tensor(allowed)
    assert valid.any(1).all() and not (y&~valid).any()
    obs=x[ix[valid].unique()[::7]].float().flatten(0,1)
    model.mu.copy_(obs.mean(0))
    model.sd.copy_(obs.std(0).clamp_min(.015))
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for ep in range(7):
        for rows in torch.randperm(len(y),device='cuda').split(192):
            t=ix[rows]
            delta,cost=model(x[t],c[t])
            target=y[rows]
            # Normalize over hard false purchases, not over the full catalog.
            negatives=valid[rows]&~target
            pair=(cost*negatives).sum()/negatives.sum()
            logits=(s[rows]+delta).masked_fill(~valid[rows],-1.e6)
            final=-(F.log_softmax(logits,1)*target).sum()/target.sum().clamp_min(1)
            loss=pair+final
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    assert torch.isfinite(loss)
    return np.array([pair.item(),final.item(),model.strength.sigmoid().item()])

def checkpoint(i,arm):return D/f'cut_{i}_{arm}.pt'
def train(i,arm,ix,x,c,s,y,proof,verify):
    torch.manual_seed(621+i)
    model=Locator(arm).cuda()
    file=checkpoint(i,arm)
    if not file.exists():
        assert not verify
        start=time.perf_counter()
        stat=learn(model,x,c,ix,s,y)
        temp=file.with_suffix('.tmp')
        torch.save(dict(weights=model.state_dict(),proof=proof,arm=arm,fold=i,
                   train=time.perf_counter()-start,stat=stat.tolist()),temp)
        temp.rename(file)
    v=torch.load(file,weights_only=True,map_location='cuda')
    assert (v['proof'],v['fold'],v['arm'])==(proof,i,arm)
    model.load_state_dict(v['weights'])
    model.eval()
    with torch.no_grad():
        sample=tensor(ix[:4]).long()
        a=x[sample];b=c[sample]
        v0=model(a,b)[0]
        torch.testing.assert_close(v0,model(a.flip(-2),9-b)[0])
        if arm=='distance':
            a[...,35:]=0
            torch.testing.assert_close(v0,model(a,b)[0])
    return model,v['train'],v['stat']

def run(verify):
    torch.use_deterministic_algorithms(True)
    a,x,c=recover()
    g,_,tr,b,_=design()
    proof=[sha(f) for f in [GPU,MAP,PRIOR]]
    models={};files=[];seconds=0
    for n,q,p,k,s in folds():
        if not n.isnumeric():break
        i=int(n)
        assert np.array_equal(np.sort(q),np.repeat(tr[b[tr]!=i],2))
        ix=a[n+'_at']; w=a[n+'_first']
        loc=leaders(p,k,s)
        assert np.array_equal(w,np.take_along_axis(p,loc,1)) and np.array_equal(a[n+'_row'],q)
        assert np.array_equal(w,a['keys'][ix]%50000)
        assert not np.isin(np.r_[g[q],w.ravel()],g[tr[b[tr]==i]]).any()
        y=w==g[q,None]
        assert np.unique(q[y.any(1)]).size==y.sum()
        for arm in ARMS:
            net,t,stat=train(i,arm,ix,x,c,np.take_along_axis(s,loc,1),y,proof,verify)
            models[i,arm]=net
            seconds+=t
            files.append(sha(checkpoint(i,arm)))
            print(i,arm,np.round(stat,4),round(t,1),flush=True)
        if not verify:pace()
    start=time.perf_counter()
    data={}
    with torch.no_grad():
        for n in ('race','link'):
            q=a[n+'_row']
            assert np.array_equal(q,np.tile(tr,2))
            ix=a[n+'_at'][:,10:]
            v=np.full((2,*ix.shape),np.nan,'f')
            for i in range(4):
                rows=np.flatnonzero(b[q]==i)
                for j,arm in enumerate(ARMS):
                    for chunk in np.array_split(rows,12):
                        loc=tensor(ix[chunk]).long()
                        v[j,chunk]=models[i,arm](x[loc],c[loc])[0].cpu().numpy()
            assert np.isfinite(v).all()
            data[n]=v
    data.update(proof=proof,weights=files)
    if MODEL.exists():
        z=np.load(MODEL)
        for k,r in data.items(): np.testing.assert_array_equal(z[k],r)
    else:
        assert not verify
        save(MODEL,**data,commit=commit(),fit=seconds,apply=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20)
    print('verified',sha(MODEL)[:16],round(seconds,2),flush=True)
if __name__=='__main__':
    import os
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)
