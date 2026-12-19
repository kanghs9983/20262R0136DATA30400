"""Learn a likelihood correction only for candidates with disjoint witnesses.
A marks-only control and the joint reader get identical batches and initial state."""
import time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from link_trial import D,VIEWS,N,W,SEED,design,save,threadpool_limits,REV,jobs
from lifecycle_fit import data
from bridge_fit import EPOCHS,Evidence,sha
from bridge_nested import parts
ARMS=('marks','joint')

class Link(nn.Module):
    def __init__(self,context):
        super().__init__()
        self.base=Evidence()
        self.context=context
        self.match=nn.Sequential(nn.Linear(28,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.finish=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1,bias=False))
        nn.init.zeros_(self.finish[-1].weight)
    def forward(self,prior,cx,rev,sem,x):
        # Each of two witnesses can be explained by a different one of three references.
        # No reference alone is a feature, nor are any raw text, dates or vocabulary keys.
        if not self.context:x=torch.cat([x[...,:9],torch.zeros_like(x[...,9:])],4)
        z=self.match(torch.cat((sem,x),4))
        y=torch.cat([z.mean((2,3)),z.amax(3).amin(2),z.amax(2).mean(2),z.amin((2,3))],2)
        delta=self.finish(y).squeeze(2)*cx[:,:,3]
        return self.base(prior,cx,rev,sem)+delta

def index(phase):
    cache={}
    for v in VIEWS:
        a=np.load(D/f'{phase}_{v}.npz')
        assert a['revision']==REV
        table=a['keys']
        assert (np.diff(table)>0).all()
        support=a['x'].astype('f')
        x=torch.as_tensor(np.concatenate((np.zeros_like(support[:1]),support)),device='cuda')
        # Keep the two tables separate. The same query can have two different partitions.
        for stage,_,j,q,p,ref,s in jobs(v,phase):
            keys=q[:,None]*N+ref.astype('i8')
            where=ref>=0
            idx=np.zeros_like(ref)
            idx[where]=np.searchsorted(table,keys[where])+1
            assert np.array_equal(table[idx[where]-1],keys[where])
            cache[(stage,v,j)]=(q,p,idx)
        cache[v]=x
    return cache

def attach(block,keys,tag,cache):
    (q,p,k,s),obs=block
    fields=[]
    for view,sub in zip(VIEWS,np.split(np.arange(len(q)),2)):
        rows,ids,idx=[np.concatenate(a) for a in zip(*(cache[tag,view,j] for j in keys))]
        assert np.array_equal(q[sub],rows) and np.array_equal(p[sub,:W],ids)
        assert np.array_equal(k[sub,:W],idx>0)
        fields.append(cache[view][torch.as_tensor(idx,device='cuda')])
    return (*obs,torch.cat(fields,0))

@torch.inference_mode()
def predict(net,test):
    net.eval()
    result=[]
    for i in range(0,len(test[0]),128):
        obs=[x[i:i+128] for x in test]
        z=net(*obs)
        if i==0:
            torch.testing.assert_close(net(*(x[:1] for x in obs)),z[:1],rtol=2e-5,atol=2e-5)
            swapped=obs[:2]+[obs[2].flip(2)]+[x.flip((2,3)) for x in obs[3:]]
            torch.testing.assert_close(net(*swapped),z,rtol=2e-5,atol=2e-5)
            absent=obs[1][:,:,3]==0
            torch.testing.assert_close(z[absent],net.base(*obs[:4])[absent])
        result.append(z.cpu().numpy())
    return np.vstack(result)

def train(i,cache,held):
    g,f,tr,b,h=design()
    learn,test,base=data(i)
    (q,p,k,s),_=learn
    ev=test[0][0]
    if i<4:
        obs=attach(learn,parts(i),'inner'+str(i),cache)
        target=attach(test,[2*i,2*i+1],'out',cache)
    else:
        obs=attach(learn,range(8),'out',cache)
        target=attach(test,[8],'out',held)
    assert (f[q]<3).all() and not np.isin(g[q],g[ev]).any()
    assert np.array_equal(np.unique(q),tr[b[tr]!=i])
    pos=p[:,:W]==g[q,None]
    label=torch.as_tensor(np.where(pos.any(1),pos.argmax(1),-1),device='cuda')
    n=len(q)//2
    use=np.flatnonzero(pos.reshape(2,n,-1).any((0,2)))
    for arm in ARMS:
        path=D/f'{arm}{i}.npz'
        if path.exists():continue
        rng=np.random.default_rng(SEED+56)
        torch.manual_seed(SEED+56)
        net=Link(arm=='joint').cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02,fused=True)
        t0=time.perf_counter()
        history=[]
        for epoch in range(EPOCHS):
            order=rng.permutation(use)
            total=torch.zeros((),device='cuda')
            for j in range(0,len(order),64):
                u=torch.as_tensor(order[j:j+64],device='cuda')
                batch=torch.cat((u,u+n))
                opt.zero_grad(set_to_none=True)
                z=net(*[x[batch] for x in obs])
                loss=F.cross_entropy(z,label[batch],ignore_index=-1,reduction='sum')
                (loss/(label[batch]>=0).sum()).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
                total+=loss.detach()
            history.append(total.item()/pos.sum())
        elapsed=time.perf_counter()-t0
        t=time.perf_counter()
        score=predict(net,target)
        infer=time.perf_counter()-t
        assert np.isfinite(score).all()
        cp=D/f'{arm}{i}.pt'
        if cp.exists():
            old=torch.load(cp,weights_only=True)
            for key,x in net.state_dict().items():torch.testing.assert_close(x,old[key])
        else:torch.save(net.state_dict(),cp)
        save(path,q=ev,base=base,score=score,train=q[use],seconds=elapsed,infer=infer,loss=history,
             peak=torch.cuda.max_memory_allocated()/2**20,checkpoint=sha(cp))
        print(i,arm,round(history[-1],4),round(elapsed,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        cache=index('train')
        for i in range(4):train(i,cache,None)
