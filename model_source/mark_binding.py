"""Estimate which of 120 assignments of five metadata rows belongs to
five observed reviews. Hold the two multisets fixed. This is a probability
model for the assignment, not for how often the product occurs."""
from itertools import permutations
import math,time
import numpy as np
import torch
from torch.nn.functional import normalize
from graph_inputs import origin,extract,design,sha,unpack,save,threadpool_limits
from bridge_embed import R,read
from local_history import inputs
from deep_train import commit
from deep_records import reader

D=R/'mark_binding'
D.mkdir(exist_ok=True)
OBS=D/'observations.npz'
FIT=D/'frozen.npz'
MARK=R/'v332_family/local.npz'
def sources():return [sha(MARK),*origin()]
def prepare():
    if OBS.exists():
        assert np.load(OBS)['proof'].tolist()==sources()
        return
    t=time.perf_counter()
    g,f,tr,b,h=design()
    assert len(tr)==len(np.unique(g[tr]))==7679
    m=np.load(MARK)
    ids,data,sig=inputs()
    assert np.array_equal(ids[tr],g[tr]) and np.array_equal(data[tr],m['meta'][tr])
    assert np.array_equal(sig[tr],m['digest'][tr])
    date,rating,votes,purchased=data[tr].transpose(2,0,1)
    span=np.ptp(date,1,keepdims=True)
    # Ties are exchangeable. No feature is based on an input row number.
    rank=np.sign(date[:,:,None]-date[:,None,:]).sum(2)/4
    marks=np.stack([rating-4,rating==5,rating<3,votes,votes>0,purchased,
                    rank,(date-date.mean(1,keepdims=True))/(span+60),votes*purchased,
                    (rating-4)*purchased],2).astype('f')
    length=np.log1p(np.diff(unpack('review')[0]).reshape(-1,5)[tr])
    a=read()[0]
    center=a[f[:len(a)]==0].mean((0,1))
    x=a[tr]-center
    x/=np.linalg.norm(x,axis=2,keepdims=True).clip(1.e-6)
    sim=x@x.transpose(0,2,1)
    np.einsum('bii->bi',sim)[:]=0
    # Review-only explanation is shared among all listings in the slate.
    context=np.stack([length,length**2,sim.mean(2),sim.max(2)],2).astype('f')
    # Never restrict the auxiliary fit to products with an existing hit.
    # Obtain edges for all learning pairs independently of retrieval.
    truth=extract(tr.astype('i8')*50000+g[tr])
    save(OBS,q=tr,context=context,marks=marks,truth=truth,
         seconds=time.perf_counter()-t,proof=sources(),commit=commit())
    print('available training products',len(tr),'seconds',round(time.perf_counter()-t,2),flush=True)

def table(device):
    c=torch.tensor(list(permutations(range(5))),device=device)
    return torch.nn.functional.one_hot(c,5).float().view(120,25).T.contiguous()

def features(x,w):
    # Equal permutations are summed with multiplicity, even for tied values.
    return (x-x.mean(1,keepdim=True)),(w-w.mean(1,keepdim=True))

def factor(x,w,beta):
    return (x@beta)@w.transpose(1,2)

def scale(x):return x.square().mean((0,1)).sqrt().clamp_min(.01)
def fit(x,w,t):
    x,w=features(x,w)
    u,v=scale(x),scale(w)
    x=x/u;w=w/v
    beta=torch.zeros((x.shape[2],w.shape[2]),device=x.device,requires_grad=True)
    opt=torch.optim.LBFGS([beta],max_iter=60,history_size=10,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        logits=factor(x,w,beta).flatten(1)@t
        loss=-logits.log_softmax(1)[:,0].mean()+.05*beta.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return beta.detach()/u[:,None]/v[None]

def exact(x,w,beta,t):
    x,w=features(x,w)
    score=factor(x,w,beta).flatten(1)@t
    return score.log_softmax(1)+math.log(120.)

def train():
    prepare()
    if FIT.exists():
        assert np.load(FIT)['proof']==sha(OBS)
        return
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    obs=np.load(OBS)
    g,_,tr,b,_=design()
    assert np.array_equal(obs['q'],tr)
    context,w,e=[torch.as_tensor(obs[a],device='cuda') for a in ('context','marks','truth')]
    tab=table('cuda')
    model=[];pred=np.full((len(tr),2,120),np.nan,'f')
    for i in range(4):
        train=np.where(b[tr]!=i)[0]
        ev=np.where(b[tr]==i)[0]
        assert not np.isin(g[tr[ev]],g[tr[train]]).any()
        for j,x in enumerate([context,torch.cat([context,e],2)]):
            beta=fit(x[train],w[train],tab)
            pred[ev,j]=exact(x[ev],w[ev],beta,tab).cpu().numpy()
            if j==1:model.append(beta.cpu().numpy())
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(np.exp(pred).mean(2),1,atol=2.e-6)
    save(FIT,pred=pred,beta=model,proof=sha(OBS),fold=b[tr],seconds=time.perf_counter()-t,
         peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('locked',len(tr),'products',round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):train()
