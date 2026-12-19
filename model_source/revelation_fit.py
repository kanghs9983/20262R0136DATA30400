"""Train an observed-bid and an intervention-aware judge on one matched pilot.
Only scores available under the same outer exclusion can enter the training list."""
import time,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from revelation_packet import (D,LOCAL,PACK,BACK,proof,ROOT,INDEX,sha,commit,save,design,
                              threadpool_limits,FOLD)
from revelation_t4 import law,counts
from frontier_fit import features
from setwise_train import pace

ARMS=['ordinary','historical','counterfactual']
EPOCHS=9
STORE=ROOT/'reveal_models'
STORE.mkdir(exist_ok=True)
def model(a):return STORE/f'{a}.pt'
def result(a):return STORE/f'{a}.npz'
def source():return [sha(f) for f in (LOCAL,PACK,BACK,INDEX)]
def material():
    a=dict(np.load(LOCAL))
    b=np.load(BACK)
    assert a['inputs'].tolist()==proof() and a['packet']==sha(PACK)==b['digest']
    jump=b['chance'][a['rows']]
    n=len(jump)
    jump=jump[np.arange(n)[:,None],a['cols']]
    packet=np.load(PACK)[a['rows']][np.arange(n)[:,None],a['cols']]
    ix=np.linspace(0,n-1,32,dtype=int)
    cpu=law(counts(torch.as_tensor(packet[ix]))).numpy()
    np.testing.assert_allclose(cpu,jump[ix],rtol=0,atol=.00025)
    assert (jump[~a['live']]==0).all()
    values=a['bids'];expected=np.rint((values-values.max((1,2),keepdims=True))*2048).astype('i')
    assert np.array_equal(packet[a['live']],expected[a['live']])
    assert (jump[~a['seen'],0]==jump[~a['seen'],1]).all()
    g,_,tr,buck,h=design()
    q=tr[a['seq']]
    inside=tr[buck[tr]!=FOLD]
    outside=tr[buck[tr]==FOLD]
    n0=len(inside)
    assert np.array_equal(np.sort(q[:n0]),inside) and np.array_equal(q[n0:],np.tile(outside,4))
    assert not np.intersect1d(g[inside],g[outside]).size
    z=dict(np.load(INDEX))
    assert np.array_equal(tr,z['q'])
    x=features(z)
    # Train-only moments. No use of test-case order, identities or cross-query statistics.
    m=s=cnt=0.
    for j in range(0,n0,100):
        sl=slice(j,min(j+100,n0))
        c=x[a['seq'][sl]][a['live'][sl]].astype('d')
        m+=c.sum(0);s+=np.einsum('ij,ij->j',c,c);cnt+=len(c)
    mu=m/cnt
    std=np.sqrt((s/cnt-mu**2).clip(1.e-6))
    def device(x):return torch.as_tensor(x,device='cuda')
    goal=(z['p'][a['seq'][:n0]]==g[q[:n0],None])&a['live'][:n0]
    assert goal.sum(1).max()==1
    y=np.where(goal.any(1),goal.argmax(1),-1)
    args=(device(x),device(a['seq'].astype('i8')),device(a['live']),device(a['seen']),
          device(values),device(jump.reshape(len(jump),600,4)))
    print('verified intervention',len(y),int((y>=0).sum()),flush=True)
    return args,device(y),mu,std

class Judge(nn.Module):
    def __init__(self,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer('sd',torch.as_tensor(sd,dtype=torch.float32))
        self.project=nn.Sequential(nn.Linear(len(mu),32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.join=nn.Sequential(nn.Linear(16*3+10,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.zeros_(self.join[-1].bias)
        nn.init.zeros_(self.join[-1].weight)

    def forward(self,inputs,i,arm):
        x,seq,live,seen,bids,prob=inputs
        ok=live[i]
        present=seen[i]
        e,s=bids[i].unbind(2)
        def valid(t):return torch.where(ok,t,-1.e5)
        def feat(t):return valid(t)-valid(t).topk(10,1).values[:,-1:]
        def center(t):return valid(t).log_softmax(1)
        u=self.project(((x[seq[i]].float()-self.mu)/self.sd).clamp(-6,6))
        def consensus(v):return (v.exp()[:,:,None]*u).sum(1,keepdim=True).expand_as(u)
        a,b=center(e),center(s)
        votes=torch.stack([feat(e)/4.,feat(s)/4.,s-e,a/5.,b/5.,present.float()],2)
        risk=prob[i].float()
        if arm!='counterfactual':risk=risk*0.
        data=torch.cat([u,consensus(a),consensus(b),votes.clamp(-6.,6.),risk],2)
        correction=self.join(data).squeeze(-1)
        return valid(s+correction)

def loss(z,y,v,arm):
    if arm=='ordinary':
        return fn.cross_entropy(z,y,ignore_index=-1)
    # Proper change of measure. With no movement, the same curriculum
    # is used in the historical and the counterfactual task.
    a,b=v.float().unbind(-1)
    mass=.2+.8*4*b*(1-b)
    if arm=='counterfactual':mass=mass+abs(a-b)
    row=y>=0
    w=mass.gather(1,y.clamp_min(0)[:,None]).flatten()*row
    err=fn.cross_entropy(z+mass.log(),y,ignore_index=-1,reduction='none')
    return (err*w).sum()/w.sum().clamp_min(.01)

def learn(dataset,arm,verify,*,factory=Judge,receipt=source,model=model,result=result,ordinary=False,objective=None):
    z,y,mu,std=dataset
    torch.manual_seed(304475)
    torch.cuda.reset_peak_memory_stats()
    net=factory(mu,std).cuda()
    sig=receipt()
    if not model(arm).exists():
        assert not verify
        t=time.perf_counter()
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.06,fused=True)
        history=[]
        for epoch in range(EPOCHS):
            seen=0
            total=0.
            for i in torch.randperm(len(y),device='cuda').split(64):
                opt.zero_grad(set_to_none=True)
                scores=net(z,i,arm)
                if objective is not None:value=objective(scores,y[i],i,arm)
                elif ordinary:value=fn.cross_entropy(scores,y[i],ignore_index=-1)
                else:value=loss(scores,y[i],z[-1][i][:,:,[1,3]],arm)
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                total+=value.detach()*len(i)
                seen+=len(i)
            history.append(float(total)/seen)
            if epoch==5:opt.param_groups[0]['lr']*=.3
            if epoch%3==2:pace()
        path=model(arm).with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),loss=history,fit=time.perf_counter()-t,source=sig,arm=arm,
                        peak=torch.cuda.max_memory_allocated()/2**20,commit=commit()),path)
        path.rename(model(arm))
    net.eval()
    checkpoint=torch.load(model(arm),map_location='cpu',weights_only=True)
    assert checkpoint['source']==sig and checkpoint['arm']==arm and len(checkpoint['loss'])==EPOCHS
    for k in ('mu','sd'):torch.testing.assert_close(getattr(net,k).cpu(),checkpoint['net'][k])
    net.load_state_dict(checkpoint['net'])
    t=time.perf_counter()
    with torch.inference_mode():
        values=[]
        for i in torch.arange(len(y),len(z[1]),device='cuda').split(64):
            score=net(z,i,arm)
            if not values:torch.testing.assert_close(score[:1],net(z,i[:1],arm),atol=1.e-4,rtol=1.e-5)
            values.append(score.cpu().numpy())
    scores=np.vstack(values)
    assert np.isfinite(scores).all()
    if result(arm).exists():
        old=np.load(result(arm))
        assert old['origin']==sha(model(arm))
        np.testing.assert_allclose(scores,old['s'],rtol=0,atol=1.e-4)
    else:
        assert not verify
        save(result(arm),s=scores,origin=sha(model(arm)),fit=checkpoint['fit'],
             seconds=time.perf_counter()-t,peak=max(checkpoint['peak'],torch.cuda.max_memory_allocated()/2**20),
             commit=commit())
    print(arm,'fit',round(checkpoint['fit'],2),np.round(checkpoint['loss'][::4],3),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        a=material()
        for method in ARMS:learn(a,method,'--verify' in sys.argv)
