"""Contrast calendar/mark acquisition over all 50k products with the same
catalog nuisance function and shuffled versus observed event associations."""
import sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from universe_prior import X,D,DONOR,training,source,sha,save,commit,pace,threadpool_limits
from universe_train import GALLERY,design,groups,G,BLOCK
from universe_infer import LOCK,path

ROOT=D.parent
STYLE=ROOT/'lifecycle_oof/fields.npz'
CLOCK=GALLERY/'clock.npz'
META=ROOT/'v332_family/local.npz'
ARMS=['appearance','shuffled','observed']
LABELS=['acquisition',*ARMS]
EPOCHS=6
SEED=304905
def dependencies():return source()+[sha(x) for x in (STYLE,CLOCK,META,DONOR)]
def file(tag):return X/f'{tag}.pt'

def material():
    g,f,tr,b,h=design()
    donor=groups()['donor']
    style=np.load(STYLE)
    assert np.array_equal(style['donor'],donor)
    x=style['x']
    meta=np.load(META)
    np.testing.assert_array_equal(meta['g'][:len(g)],g)
    m=meta['meta'][:len(g)].astype('d')
    # Preserve which event carried a mark. Neither query order nor the SKU
    # is a feature. Center timing using the same fixed donor population.
    t=m[:,:,0]
    center=np.sort(t[donor].ravel())
    date=(np.searchsorted(center,t)/len(center)-.5)
    relative=(t-t.mean(1,keepdims=True))/t.std(1,keepdims=True).clip(1.)
    observed=np.stack([m[:,:,1]-4,m[:,:,1]<=2,m[:,:,2],m[:,:,2]>0,m[:,:,3]],2)
    z=np.einsum('qti,qtj->qij',np.stack([date,relative],2),observed)/5.
    raw=np.c_[np.load(CLOCK)['y'][:len(g)],z.reshape(len(t),-1)]
    v=((raw-raw[donor].mean(0))/raw[donor].std(0).clip(.01)).clip(-4,4).astype('f')
    assert x.shape[0]==G and v.shape[1]==55
    assert np.isfinite(x).all() and np.isfinite(v).all()
    return torch.from_numpy(x).float().cuda(),torch.from_numpy(v).cuda()

class Tilt(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Dropout(.2),nn.Linear(48,24),nn.SiLU())
        self.event=nn.Linear(24,h+1,bias=False)
        nn.init.zeros_(self.event.weight)
    def codes(self,x):
        return self.event(self.body(x))
    def score(self,v,c):
        return c[None,:,0]+v@c[:,1:].T/(v.shape[1]**.5)

def build(x,v):
    return Tilt(x.shape[1],v.shape[1]).cuda()
def restore(tag,x,v,digest):
    z=torch.load(file(tag),map_location='cpu',weights_only=True)
    assert z['proof']==digest and z['method']==tag and z['epochs']==EPOCHS
    net=build(x,v)
    net.load_state_dict(z['state'])
    return net.eval(),z
def fit(tag,x,v,priors,gold,train,digest):
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    torch.manual_seed(SEED)
    net=build(x,v)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.08,fused=True)
    target=torch.as_tensor(gold[train],device='cuda',dtype=torch.long)
    labels=train if tag!='shuffled' else np.random.default_rng(SEED+1).permutation(train)
    obs=v[labels].clone()
    if tag=='appearance':obs.zero_()
    history=[]
    for epoch in range(EPOCHS):
        ll=torch.zeros((),device='cuda')
        for i in torch.randperm(len(train),device='cuda').split(96):
            score=priors[i]+net.score(obs[i],net.codes(x))
            loss=F.cross_entropy(score,target[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            ll+=loss.detach()*len(i)
        history.append(float(ll/len(train)))
        if epoch==EPOCHS-3:
            for group in opt.param_groups:group['lr']*=.3
        pace()
    temp=file(tag).with_suffix('.tmp')
    torch.save(dict(proof=digest,state=net.state_dict(),epochs=EPOCHS,history=history,method=tag,fit=time.perf_counter()-t,
                     peak=torch.cuda.max_memory_allocated()/2**20,commit=commit()),temp)
    temp.rename(file(tag))
    print(tag,np.round(history,5),round(time.perf_counter()-t,1),flush=True)

def run(verify):
    z=np.load(DONOR)
    assert z['proof'].tolist()==source()
    g,_,tr,b,_=design()
    train=z['q']
    np.testing.assert_array_equal(train,groups()['donor'])
    assert not np.intersect1d(g[train],g[tr]).size
    digest=dependencies()
    x,v=material()
    if not all(file(t).exists() for t in ARMS):
        assert not verify
        priors=torch.empty((len(train),G),device='cuda')
        for j,h in enumerate(z['hashes']):
            assert sha(training(j))==h
            priors[j*BLOCK:(j+1)*BLOCK].copy_(torch.from_numpy(np.load(training(j))))
        for tag in ARMS:
            if not file(tag).exists():fit(tag,x,v,priors,g,train,digest)
        del priors
    for tag in ARMS:restore(tag,x,v,digest)
    print('locked all event heads',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)
