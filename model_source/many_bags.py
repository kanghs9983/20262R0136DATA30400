"""All-product contrastive training on disjoint 2+3 purchases. No synthetic text or inference labels."""
from pathlib import Path
from itertools import combinations
from datetime import datetime,timezone,timedelta
import sys,time
import torch
from torch import nn
from torch.nn import functional as nnf
import numpy as np
from bridge_embed import read as buyers,DIR as INDIV,REV,N
from identity_control import verified
from endpoint_states import ROOTX,FileLock,checkpoint,save,sha,pause,threadpool_limits,design,commit
from local_history import SLOTS
from chance_panel import banks
from open_universe import META

ROOT=ROOTX/'rotations'
ROOT.mkdir(exist_ok=True)
RAW=Path('outputs/v332_family/local.npz')
CUTS=list(combinations(range(5),2))
BASIC=[tuple(SLOTS[v][0]) for v in ('main','alternate')]
ARMS=('rotated','fixed')
CYCLES=8
def deadline():
    if datetime.now(timezone(timedelta(hours=9)))>=datetime(2026,12,19,21,12,tzinfo=timezone(timedelta(hours=9))):
        raise InterruptedError('Limit reached, preserve time for final checks')
def path(i,t):return ROOT/f'bank_{i}_{t}.pt'
def output(i):return ROOT/f'match_{i}.npz'
def origin():
    verified()
    return [sha(Path(__file__)),sha(RAW),sha(META),REV]+[sha(INDIV/f'{i}.npz') for i in range(0,N*5,1024)]

def partition(i):
    assert i in (1,2,3)
    g,f,tr,b,h=design()
    fit=np.sort(np.r_[np.where(f==0)[0],tr[b[tr]!=i]])
    held=tr[b[tr]==i]
    assert len(fit)+len(held)==11519 and np.unique(g[np.r_[fit,held]]).size==11519
    assert np.isin(f[fit],[0,1,2]).all() and not np.intersect1d(g[fit],g[held]).size
    assert np.max(np.r_[fit,held])<N
    return fit,held

def inputs(i):
    fit,held=partition(i)
    raw=np.load(RAW)
    g,f,tr,b,h=design()
    assert np.array_equal(raw['g'][:N],g[:N])
    assert len(np.unique(raw['digest'][:N]))==5*N
    # Source embeddings computed independently per review. All statistics are fit only.
    x=buyers()[0]
    m=raw['meta'][:N]
    date=m[:,:,0]
    freq=np.geomspace(1/2400,1/6,48).astype('f')
    angle=(date[:,:,None]-18000)*freq
    clock=np.concatenate([np.cos(angle),np.sin(angle)],axis=2)
    cov=np.concatenate([m,clock],axis=2)
    cov=(cov-cov[fit].mean((0,1)))/cov[fit].std((0,1)).clip(.01)
    x-=x[fit].mean((0,1))
    u=nnf.normalize(torch.tensor(x,device='cuda'),dim=2)
    t=torch.tensor(cov.clip(-6,6),device='cuda')
    assert u.shape==(N,5,1024) and t.shape==(N,5,100)
    return u,t

class SetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.event=nn.Sequential(nn.Linear(1124,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.18),nn.Linear(384,256))
        self.reliability=nn.Sequential(nn.Linear(264,64),nn.GELU(),nn.Linear(64,2))
        self.context=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,256))
        self.scale=nn.Parameter(torch.tensor([26.,5.,6.]).log())

    def forward(self,u,t):
        # Leave-one-out agreement and dispersion within this side only.
        n=u.shape[1]
        def affinity(a):
            return (a*(a.sum(1,keepdim=True)-a)).sum(2,keepdim=True)/(n-1)
        z=self.event(torch.cat([u*32,t],2))
        a=nnf.normalize(z,dim=-1)
        c=nnf.normalize(t[:,:,4:],dim=-1)
        spread=(a-a.mean(1,keepdim=True)).square().sum(-1,keepdim=True)
        weights=self.reliability(torch.cat([z,t[:,:,:4],affinity(u),affinity(a),affinity(c),spread],2)).softmax(1)
        first=(z*weights[:,:,:1]).sum(1)
        second=self.context(torch.cat([first,z.amax(1)],1))
        blocks=[(u*weights[:,:,:1]).sum(1),(c*weights[:,:,1:]).sum(1),first+second]
        w=self.scale.clamp(max=4.4).mul(.5).exp()
        return torch.cat([nnf.normalize(x)*w[j] for j,x in enumerate(blocks)],1)

def both(net,u,t,ix,left):
    right=[j for j in range(5) if j not in left]
    assert len(set(left))==2 and len(right)==3
    x=u[ix];m=t[ix]
    return [net(x[:,s],m[:,s]) for s in (list(left),right)]

def backward(x,y,chunk=320,half=True):
    # Exact full support in each denominator. Reconnect the two gradient sums once.
    tx=(x.detach().half() if half else x.detach()).requires_grad_()
    ty=(y.detach().half() if half else y.detach()).requires_grad_()
    n=len(x)
    d=torch.zeros(2,device=x.device)
    for a,b in [(tx,ty),(ty,tx)]:
        for j in range(0,n,chunk):
            scores=(a[j:j+chunk]@b.T).float()
            truth=torch.arange(j,j+len(scores),device=x.device)
            loss=nnf.cross_entropy(scores,truth,reduction='sum')
            (loss*(.5/n)).backward()
            d[0]+=loss.detach()
            d[1]+=(scores.detach().argmax(1)==truth).sum()
    torch.autograd.backward([x,y],[tx.grad.float(),ty.grad.float()])
    return d/(2*n)

def tests():
    torch.manual_seed(304131)
    x,y=[torch.randn(19,8,requires_grad=True) for _ in range(2)]
    z=x@y.T
    target=torch.arange(len(x))
    loss=.5*(nnf.cross_entropy(z,target)+nnf.cross_entropy(z.T,target))
    ref=torch.autograd.grad(loss,[x,y])
    r=backward(x,y,chunk=4,half=False)
    torch.testing.assert_close(r[0],loss)
    for v,u in zip([x,y],ref):torch.testing.assert_close(v.grad,u)
    model=SetEncoder().eval()
    a=nnf.normalize(torch.randn(4,3,1024),dim=-1)
    b=torch.randn(4,3,100)
    torch.testing.assert_close(model(a,b),model(a.flip(1),b.flip(1)))
    torch.testing.assert_close(model(a,b)[:1],model(a[:1],b[:1]))
    assert len(CUTS)==10 and np.all(np.bincount(np.ravel(CUTS))==4)

def learn(i,arm,u,t,fit,sig,check):
    torch.manual_seed(304131+i)
    model=SetEncoder().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02,fused=True)
    rng=np.random.default_rng(304131+i)
    schedule=[]
    for cycle in range(CYCLES):
        order=rng.permutation(10)
        schedule.extend([CUTS[j] if arm=='rotated' else BASIC[j%2] for j in order])
    file=path(i,arm)
    start=0;prev=0.;history=[]
    if file.exists():
        state=torch.load(file,map_location='cpu',weights_only=True)
        assert state['source']==sig and state['arm']==arm and state['i']==i
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['rng'])
        start=state['step'];prev=state['seconds'];history=state['history']
    if check:assert start==len(schedule)
    index=torch.tensor(fit,device='cuda')
    tic=time.perf_counter()
    for j in range(start,len(schedule)):
        if j%5==0:deadline();pause()
        opt.zero_grad(set_to_none=True)
        x,y=both(model,u,t,index,schedule[j])
        cost=backward(x,y)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        history.append([float(n) for n in cost])
        if j==0 or (j+1)%10==0:
            sec=prev+time.perf_counter()-tic
            checkpoint(file,source=sig,i=i,arm=arm,step=j+1,n=len(fit),seconds=sec,
                       history=history,model=model.state_dict(),opt=opt.state_dict(),
                       rng=torch.cuda.get_rng_state(),commit=commit())
            print('bank',i,arm,j+1,'of',len(schedule),'CE/R1',np.round(np.mean(history[-10:],0),4),
                  's',round(sec,1),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return model.eval()

@torch.no_grad()
def predict(i,models,u,t,held,sig,check):
    start=time.perf_counter()
    g,_,tr,b,h=design()
    masks,receipt=banks()
    assert np.load(META)['bank'].tolist()==receipt
    inv=np.full(50000,-1)
    inv[g[:N]]=np.arange(N)
    dst=output(i)
    out=np.full((2,3,len(held),24),-1,'i')
    values=np.zeros_like(out,dtype='f')
    # Inner reference panel cannot contain the calibration partner. Each
    # product is observed through exactly one disjoint reference condition.
    assert (masks[:,4,h[held],g[held]].sum(0)==1).all()
    for v,view in enumerate(['main','alternate']):
        left,right=SLOTS[view]
        assert tuple(left)==BASIC[v] and set(left).isdisjoint(right)
        for fold in np.unique(h[held]):
            rows=np.where(h[held]==fold)[0]
            ids=np.flatnonzero(masks[v,4,fold])
            index=inv[ids]
            assert (index>=0).all() and not np.isin(held[h[held]!=fold],index).any()
            x=u[held[rows]][:,left]
            m=t[held[rows]][:,left]
            r=u[index][:,right]
            n=t[index][:,right]
            for a,model in enumerate([None,*models]):
                fn=lambda x,t:nnf.normalize(x.mean(1)) if model is None else model(x,t)
                anchor=fn(x,m)
                memory=fn(r,n)
                torch.testing.assert_close(anchor[:3],fn(x[:3],m[:3]),atol=2.e-5,rtol=2.e-5)
                score=anchor@memory.T
                val,sel=score.topk(24,dim=1)
                out[v,a,rows]=ids[sel.cpu().numpy()]
                values[v,a,rows]=val.cpu().numpy()
    assert out.min()>=0 and (np.diff(np.sort(out,axis=-1),axis=-1)>0).all()
    data=dict(q=held,top=out,score=values,src=sig,weights=[sha(path(i,a)) for a in ARMS])
    if dst.exists():
        s=np.load(dst)
        for k,a in data.items():
            if k=='score':np.testing.assert_allclose(a,s[k],atol=1.e-5)
            else:np.testing.assert_array_equal(a,s[k])
    else:
        assert not check
        save(dst,**data,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('bank predictions verified',i,len(held),flush=True)

def run(i,check):
    torch.set_num_threads(2)
    tests()
    torch.cuda.reset_peak_memory_stats()
    sig=origin()
    fit,held=partition(i)
    u,t=inputs(i)
    print('book',i,'training',len(fit),'held',len(held),'distinct cuts',10*len(fit),flush=True)
    models=[learn(i,a,u,t,fit,sig,check) for a in ARMS]
    predict(i,models,u,t,held,sig,check)
if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=1800),threadpool_limits(2):
        run(int(sys.argv[1]),'--verify' in sys.argv)
