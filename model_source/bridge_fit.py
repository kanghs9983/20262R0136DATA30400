"""Learn from real OOF rivals on two matched observations of the same product.
Neither context of a pair is visible at inference on the other context.
"""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from bridge_fields import BASE,D,N,design,VIEWS,sha,save,threadpool_limits
from strong_bank import SEED
from arena_learn import inclusion

W=64
EPOCHS=6
ARMS=('blind','softmax','subset','paired')
DEVICE='cuda'

def load(parts,source=D,key=None,prefix=''):
    if key is None:key=sha(BASE/'panel.npz')
    names=['q','p','k','s','cold','raw','review','edge']
    def block(v,j):
        z=np.load(source/f'{prefix}{v}{j}.npz')
        assert z['panel']==key
        return [z[n] if n in ['q','p','k','s'] else z[n][:,:W].copy() for n in names]
    columns=[np.concatenate(x) for x in zip(*(block(v,j) for v in VIEWS for j in parts))]
    q,p,k,s,cold,raw,r,a=columns
    assert np.array_equal(*np.split(q,2)) and len(np.unique(q))*2==len(q)
    assert (np.diff(s,axis=1)<=0).all() and not a[~k[:,:W]].any()
    assert np.isin(design()[4][q],parts).all()
    # Product-aligned cold evidence is the same in both counterfactual markets.
    def t(x):return torch.as_tensor(x,device=DEVICE).float()
    prior=t(s[:,:W])
    b=t(cold)
    known=t(k[:,:W])
    l=t(raw)
    z=((l-l.mean(1,True))/l.std(1,keepdim=True).clamp_min(.0001)).clamp(-6,6)
    cx=torch.cat((torch.stack(((prior-prior[:,9:10])/3,b/4,(prior-b)/3,known),2),z/2),2)
    return (q,p,k,s),(prior,cx,t(r),t(a))

class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,8),nn.SiLU())
        self.pair=nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,6),nn.SiLU())
        self.joint=nn.Sequential(nn.Linear(7+8*3+6*3,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.joint[-1].weight)

    def forward(self,prior,cx,r,a,blind=False):
        # Contrast each review with the credible rival distribution, not random documents.
        # Only within the current request. Reference edges use a separate disjoint pool.
        w=F.softmax(prior,1)[:,:,None]
        y=r[:,:,:,1]
        delta=y-(w*y).sum(1,True)
        support=F.softmax(y,dim=1)
        v=self.read(torch.cat((r,delta[...,None],support[...,None]),3))
        ew=self.pair(a)
        edges=torch.cat((ew.mean((2,3)),ew.amax(3).amin(2),ew.amax((2,3))),2)*cx[:,:,3:4]
        proof=torch.cat((v.mean(2),v.amax(2),v.amin(2),edges),2)
        if blind:proof=torch.zeros_like(proof)
        diff=self.joint(torch.cat((cx,proof),2)).squeeze(-1)
        return prior+diff

def risk(arm,score,y,prior):
    valid=y>=0
    if arm=='subset':return inclusion(score[valid],y[valid]).mean()
    def single(z):
        return F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
    cost=single(score)
    if arm=='softmax':return cost[valid].mean()
    # Smooth max of excess log loss per product. An easy view cannot pay for
    # breaking an already correct decision in the other. Missing slates have zero weight.
    excess=(cost-single(prior)).masked_fill(~valid,-torch.inf)
    return torch.logsumexp(excess,0).mean()

def forward(net,obs,ix,blind):
    return net(*(a[ix] for a in obs),blind=blind)

@torch.no_grad()
def infer(net,obs,blind):
    net.eval()
    test=[x[:5] for x in obs]
    expected=net(*test,blind=blind)
    # The frozen boundary (10th score) is recomputed on ordered inputs in load().
    idx=torch.arange(W,device=DEVICE).flip(0)
    u,v,r,a=[x[:,idx] for x in test]
    actual=net(u,v,r.flip(2),a.flip((2,3)),blind=blind)
    torch.testing.assert_close(expected,actual[:,idx],atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(expected[:1],net(*(x[:1] for x in test),blind=blind),atol=2e-5,rtol=2e-5)
    out=torch.cat([net(*(x[i:i+192] for x in obs),blind=blind)
        for i in range(0,len(obs[0]),192)]).cpu().numpy()
    assert np.isfinite(out).all()
    return out

def fit():
    torch.set_num_threads(3)
    g,f,tr,b,h=design()
    (rows,p,k,s),obs=load(list(range(8)))
    (ev,_,_,_),held=load([8])
    assert np.array_equal(np.unique(rows),tr) and not np.isin(g[rows],g[ev]).any()
    assert (f[ev]==3).all() and ev.max()<N and (f[rows]<3).all()
    event=p[:,:W]==g[rows,None]
    y=np.where(event.any(1),event.argmax(1),-1).reshape(2,-1)
    ix=np.flatnonzero((y>=0).any(0))
    a=torch.as_tensor(y,device=DEVICE)
    print('fit',len(ix),'eligible slates',int((y>=0).sum()),'reserve',len(ev)//2,flush=True)
    for arm in ARMS:
        path=D/f'{arm}.npz'
        if path.exists():
            assert np.load(path)['model']==sha(D/f'{arm}.pt')
            continue
        start=time.perf_counter()
        torch.manual_seed(SEED+56)
        rng=np.random.default_rng(SEED+56)
        net=Evidence().to(DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02,fused=True)
        trace=[]
        for e in range(EPOCHS):
            order=rng.permutation(ix)
            total=torch.zeros((),device=DEVICE)
            for j in range(0,len(order),64):
                u=torch.as_tensor(order[j:j+64],device=DEVICE)
                sl=torch.cat([u,u+y.shape[1]])
                opt.zero_grad(set_to_none=True)
                z=forward(net,obs,sl,arm=='blind').reshape(2,len(u),W)
                cost=risk(arm,z,a[:,u],obs[0][sl].view_as(z))
                cost.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
                total+=cost.detach()*len(u)
            trace.append(total.item()/len(order))
        torch.cuda.synchronize()
        train_time=time.perf_counter()-start
        t=time.perf_counter()
        pred=infer(net,held,arm=='blind')
        elapsed=time.perf_counter()-t
        checkpoint=D/f'{arm}.pt'
        if checkpoint.exists():
            old=torch.load(checkpoint,weights_only=True)
            for n,x in net.state_dict().items():torch.testing.assert_close(old[n],x)
        else:torch.save(net.state_dict(),checkpoint)
        save(path,ev=ev,fit=rows[ix],score=pred,loss=trace,seconds=train_time,infer=elapsed,
            peak=torch.cuda.max_memory_allocated()/2**20,model=sha(checkpoint))
        print(arm,round(train_time,2),np.round(trace,4),flush=True)

if __name__=='__main__':
    with threadpool_limits(3):fit()
