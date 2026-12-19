"""Directly train a normalized event density in each two-out slate decoder.
The shuffled arm has the same products, slates, objective and training budget."""
import time,sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from lifecycle_fields import D,N,R,B,SPAN,ACT,sha,save,design
from bridge_fit import Evidence,EPOCHS,SEED,W,load,threadpool_limits
from bridge_nested import folder,parts

ARMS=['shuffled','joint']
def data(i):
    if i<4:
        f=folder(i)
        learn=load(parts(i),f,sha(f/'calibration.npz'),prefix='train')
        target=load([2*i,2*i+1])
        anchor=np.load(f/'mined.npz')
        assert np.array_equal(anchor['q'],target[0][0])
    else:
        assert i==4
        learn=load(list(range(8)))
        target=load([8])
        anchor=np.load(R/'domain_bridge/softmax.npz')
        assert np.array_equal(anchor['ev'],target[0][0])
    return learn,target,anchor['score']

class Lifecycle(nn.Module):
    def __init__(self,feature_dim):
        super().__init__()
        self.semantic=Evidence()
        self.struct=nn.Sequential(nn.Linear(feature_dim,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.1),
                          nn.Linear(48,32),nn.SiLU(),nn.Linear(32,B*(1+SPAN+ACT)))
        nn.init.zeros_(self.struct[-1].weight)
        nn.init.zeros_(self.struct[-1].bias)
    def likelihood(self,x,event):
        early,span,activity=event.unbind(1)
        a=self.struct(x)
        n,w=a.shape[:2]
        def take(z,target):
            return z.log_softmax(-1).gather(2,target[:,None,None].expand(n,w,1)).squeeze(2)
        def conditional(z,width):
            return z.reshape(n,w,B,width).gather(2,early[:,None,None,None].expand(n,w,1,width)).squeeze(2)
        time=take(a[:,:,:B],early)
        finish=take(conditional(a[:,:,B:B*(SPAN+1)],SPAN),span)
        response=take(conditional(a[:,:,B*(SPAN+1):],ACT),activity)
        return torch.stack((time,finish,response),-1)
    def forward(self,prior,cx,r,edges,style,event):
        ll=self.likelihood(style,event)
        change=ll.sum(2)
        change=change-change.mean(1,keepdim=True)
        z=prior+change
        # All interactions and vote responsibilities adapt to the new competitive list.
        ctx=cx.clone()
        ctx[:,:,0]=(z-z.topk(10,1).values[:,-1:])/3
        ctx[:,:,1]+=change/4
        out=self.semantic(z,ctx,r,edges)
        return out,ll

@torch.inference_mode()
def forward(net,obs,styles,p,events):
    net.eval()
    z=[];ll=[]
    for a in range(0,len(p),128):
        sl=slice(a,a+128)
        args=[item[sl] for item in obs]+[styles[p[sl]],events[sl]]
        score,density=net(*args)
        if a==0:
            check=net(*[x[:1] for x in args])[0]
            torch.testing.assert_close(check,score[:1],rtol=2e-5,atol=2e-5)
            # Inputs are already ordered by the prior. No hard-coded positive position.
            flipped=net(*[x.flip(1) for x in args[:-1]],args[-1])[0]
            torch.testing.assert_close(flipped.flip(1),score,rtol=3e-5,atol=3e-5)
        z.append(score.cpu().numpy());ll.append(density.cpu().numpy())
    return np.vstack(z),np.vstack(ll)

def run(i):
    if all((D/f'{arm}{i}.npz').exists() for arm in ARMS):return
    g,f,tr,b,h=design()
    ((q,p,_,_),obs),((ev,test,_,_),target),baseline=data(i)
    all_data=np.load(D/'fields.npz')
    assert all_data['slate']==sha(R/'domain_bridge/slate_train.npz')
    conv=lambda x:torch.as_tensor(x,device='cuda')
    style=conv(all_data['x'])
    event=all_data['y']
    assert np.array_equal(*np.split(q,2)) and (f[q]<3).all()
    assert not np.isin(g[q],g[ev]).any() and not np.isin(ev,all_data['donor']).any()
    assert np.array_equal(np.unique(q),tr[b[tr]!=i]) and ev.max()<N
    pos=p[:,:W]==g[q,None]
    y=np.where(pos.any(1),pos.argmax(1),-1)
    n=len(q)//2
    use=np.flatnonzero((y.reshape(2,n)>=0).any(0))
    label=conv(y)
    items=conv(p[:,:W]).long()
    for arm in ARMS:
        path=D/f'{arm}{i}.npz'
        if path.exists():continue
        torch.manual_seed(SEED+56)
        net=Lifecycle(style.shape[1]).cuda()
        rng=np.random.default_rng(SEED+56)
        source=np.arange(n)
        if arm=='shuffled':
            perm=np.random.default_rng(SEED+964).permutation(n)
            source[perm]=np.roll(perm,1)
            assert not (source==np.arange(n)).any()
        dates=conv(event[q[np.tile(source,2)]])
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02,fused=True)
        begin=time.perf_counter()
        trace=[]
        for _ in range(EPOCHS):
            order=rng.permutation(use)
            total=torch.zeros(2,device='cuda')
            for j in range(0,len(order),64):
                m=conv(order[j:j+64])
                pair=torch.cat([m,m+n])
                idx=pair[label[pair]>=0]
                t=label[idx]
                opt.zero_grad(set_to_none=True)
                z,terms=net(*[a[idx] for a in obs],style[items[idx]],dates[idx])
                choice=F.cross_entropy(z,t)
                # Unit-weight joint scoring rule for the selected product and its observed event.
                arrival=-terms[torch.arange(len(idx),device='cuda'),t].sum(1).mean()
                (choice+arrival).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
                total+=torch.stack([choice,arrival]).detach()*len(idx)
            trace.append((total/pos.any(1).sum()).tolist())
        elapsed=time.perf_counter()-begin
        t=time.perf_counter()
        pred,ll=forward(net,target,style,conv(test[:,:W]).long(),conv(event[ev]))
        sec=time.perf_counter()-t
        assert np.isfinite(pred).all() and np.isfinite(ll).all()
        cp=D/f'{arm}{i}.pt'
        if cp.exists():
            old=torch.load(cp,weights_only=True)
            for key,x in net.state_dict().items():torch.testing.assert_close(x,old[key])
        else:torch.save(net.state_dict(),cp)
        save(path,score=pred,ll=ll.astype('f2'),base=baseline,q=ev,train=q[use],event_source=q[source],
             trace=trace,seconds=elapsed,infer=sec,peak=torch.cuda.max_memory_allocated()/2**20,
             checkpoint=sha(cp))
        print(i,arm,round(elapsed,1),np.round(trace[-1],3),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(2):
        for i in range(4):run(i)
