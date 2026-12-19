"""Learn to rank and abstain on disjoint review pairs. No inherited checkpoint scores."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fusion_benchmark import LOCAL,VEC,DIR,VIEWS
from local_history import N
from bank_catalog import load

def examples(view,mode,expanded=False):
    z,x=load(view,mode)
    a=np.load(DIR/f'{view}_{mode}_edges.npz')['x']
    original=(x,z['valid'],a,z['pool'])
    if expanded:
        key=view+('_train_add' if mode=='fit' else '_supplement')
        rows=np.load(DIR/(key+'.npz'))
        assert np.array_equal(z['query'],rows['query'])
        extra=(rows['x'],rows['valid'],np.load(DIR/(key+'_edges.npz'))['x'],rows['pool'])
        original=tuple(np.concatenate([u,w[:,2:]],axis=1) for u,w in zip(original,extra))
    return (*original,z['query'])

class Edges(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(9,20),nn.SiLU(),nn.Linear(20,12),nn.SiLU())
        self.link=nn.Sequential(nn.Linear(width+48,96),nn.LayerNorm(96),nn.SiLU(),
                      nn.Dropout(.12),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.none=nn.Parameter(torch.tensor(4.))
    def forward(self,x,f):
        a=self.edge(f)
        h=torch.cat((a.mean((2,3)),a.amax((2,3)),a.amax(3).amin(2),a.amax(2).amin(2)),2)
        return self.link(torch.cat((x,h),2)).squeeze(2)

def run(expanded=False):
    folder=DIR/'matched' if expanded else DIR
    folder.mkdir(exist_ok=True)
    dst=folder/'neural_bank.npz'
    if dst.exists():return
    torch.set_num_threads(3)
    torch.manual_seed(304287)
    torch.set_float32_matmul_precision('high')
    start=time.perf_counter()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def put(a):return torch.as_tensor(a,device=device)
    x,valid,e,p,q=[np.concatenate(v) for v in zip(*(examples(v,'fit',expanded) for v in VIEWS))]
    g=np.load(LOCAL/'layout.npz')['gold'][:N]
    assert np.array_equal(np.sort(q),np.arange(N)) and np.isin(p,g).all()
    y=(p==g[q,None])&valid
    assert (y.sum(1)<=1).all()
    def stats(t):
        flat=t.reshape(-1,t.shape[-1])[::17].astype('f')
        return np.nanmean(flat,0),np.maximum(np.nanstd(flat,0),1e-4)
    mu,sd=stats(x)
    me,se=stats(e)
    def process(a,u,s):
        return put(np.nan_to_num(((a.astype('f')-u)/s).clip(-7,7)).astype('float16'))
    tx=process(x,mu,sd);te=process(e,me,se)
    mask=put(valid)
    label=put(np.where(y.any(1),y.argmax(1),p.shape[1])).long()
    exclude=put(y)
    net=Edges(x.shape[-1]).to(device)
    del x,e
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for epoch in range(12):
        if epoch==9:opt.param_groups[0]['lr']=.001
        losses=[]
        for ix in torch.randperm(len(p),device=device).split(128):
            scores=net(tx[ix].float(),te[ix].float())
            scores=scores.masked_fill(~mask[ix],-1e4)
            logits=torch.cat([scores,net.none.expand(len(ix),1)],1)
            # Each training example contributes both its natural retrieval loss
            # and the counterfactual loss when the true reference is unavailable.
            neg=scores.masked_fill(exclude[ix],-1e4)
            loss=.5*(F.cross_entropy(logits,label[ix])+
                     F.softplus(torch.logsumexp(neg,1)-net.none).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        if epoch in [0,5,11]:print(epoch+1,float(torch.stack(losses).mean()),round(time.perf_counter()-start,2),flush=True)
    torch.save(net.state_dict(),folder/'edges.pt')
    np.savez(folder/'normalize.npz',mu=mu,sd=sd,me=me,se=se)
    train=time.perf_counter()-start
    start=time.perf_counter()
    net.eval()
    results={}
    with torch.no_grad():
        for v in VIEWS:
            x,ok,e,p,q=examples(v,'eval',expanded)
            assert np.array_equal(q,np.arange(N+800,N+4800))
            a,b=process(x,mu,sd),process(e,me,se)
            logits=torch.cat([net(i.float(),j.float())-net.none for i,j in zip(a.split(128),b.split(128))],0)
            logits[~put(ok)]=-1e4
            posterior=F.softmax(F.pad(logits,(0,1)),dim=1).cpu().numpy()
            score=logits.cpu().numpy()
            order=np.argsort(-score,axis=1,kind='stable')[:,:64]
            results[v]=np.take_along_axis(p,order,1)
            results[v+'_score']=np.take_along_axis(score,order,1)
            results[v+'_prob']=np.take_along_axis(posterior,order,1)
            results[v+'_none']=posterior[:,-1]
            assert np.take_along_axis(ok,order,1).all()
            del a,b
    np.savez(dst,**results,train=train,seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan)

if __name__=='__main__':run()
