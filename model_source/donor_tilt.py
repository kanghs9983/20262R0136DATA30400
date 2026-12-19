"""Paired conditional likelihood for order tails, internally cross-fitted.
Estimate which order statistic carries information beyond the reader. Never
train on a score that saw the pair or its reference-side product."""
import time,sys
import numpy as np
from scipy.optimize import minimize
import torch
from donor_tail import (D,EDGES,lineage,ARMS,FILE,EXTRA,ADDED,CACHE,sha,design,
                        save,threadpool_limits,pace,commit)
from donor_joint import FILE as FACT,TAGS,PRIMARY
from donor_link import LOCK as TRANSFER
from donor_challenge import V,nested,R
from deep_route import lock as graph
from whole_choice import source
from reader_ceiling import read

NAMES=['combined','raw',*ARMS]
ROUTES=['race','link']
def slate(v):return R/('oof_race' if v=='race' else 'linked_memory')/'slate_train.npz'
def combined(v):return FACT if v=='race' else TRANSFER
def out(v):return D/f'tilt_{v}.npz'
def model(i):return D/f'tilt_fit{i}.npz'
def sources(i):
    return [sha(EDGES),*[sha(nested(i,u,v)) for v in V for u in range(8) if u//2!=i]]
def proof(v):return [sha(f) for f in [slate(v),graph(v),combined(v),EDGES,*map(model,range(4))]]

class Table:
    def __init__(self):
        e=np.load(EDGES)
        assert e['sources'].tolist()==lineage() and e['arms'].tolist()==ARMS
        self.keys=e['keys']
        z=[np.load(f) for f in (FILE,EXTRA,ADDED,CACHE)]
        keys=np.concatenate([a['keys'] for a in z])
        ix=keys.argsort()
        assert np.array_equal(self.keys,keys[ix])
        raw=np.concatenate([a['x'][:,:,:2] for a in z])[ix]
        self.raw=np.sort(raw,1)[:,::-1,:].reshape(len(ix),10).astype('f')
        self.tail=e['values'].reshape(2,len(ix),10)
    def index(self,q,p):
        key=q.astype('i8')*50000+p
        i=np.searchsorted(self.keys,key)
        assert np.array_equal(self.keys[i],key)
        return i
    def channel(self,ix,t):
        return self.raw[ix] if t==0 else np.c_[self.raw[ix],self.tail[t-1,ix]]

def batches(i):
    g,_,tr,b,h=design()
    result=[]
    for v in V:
        for u in range(8):
            if u//2==i:continue
            a=np.load(nested(i,u,v))
            q,p,k,s=[a[t] for t in ['q','p','k','s']]
            assert np.array_equal(q,tr[h[tr]==u])
            truth=(p==g[q,None])&~k
            ok=truth.any(1)
            result.append((q[ok],p[ok],k[ok],s[ok],truth[ok].argmax(1)))
    q,p,k,s,y=[np.concatenate(a) for a in zip(*result)]
    assert len(q)==len(np.unique(q)) and not (b[q]==i).any()
    return q,p,k,s,y

def solve(data,s,y,k):
    mu=data.mean(0,dtype=float)
    std=data.std(0,dtype=float).clip(.001)
    x=torch.from_numpy(data).cuda()
    x=((x-torch.tensor(mu,device='cuda',dtype=x.dtype))/torch.tensor(std,device='cuda',dtype=x.dtype)).clamp(-5,5)
    # Convex conditional likelihood, identical regularization and offset.
    base=torch.from_numpy(np.where(k,-1e5,s)).cuda()
    row,col=np.where(~k)
    row,col=[torch.from_numpy(a).cuda() for a in [row,col]]
    truth=torch.from_numpy(y).cuda()
    def objective(w):
        h=torch.tensor(w,device='cuda',dtype=x.dtype)
        v=base.clone()
        v[row,col]+=x@h
        logp=v.log_softmax(1)
        loss=-logp.gather(1,truth[:,None]).double().sum()
        grad=logp.exp()
        grad.scatter_add_(1,truth[:,None],-torch.ones_like(grad[:,:1]))
        diff=x.T@grad[row,col]
        return float(loss)+24*w@w,diff.double().cpu().numpy()+48*w
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=160,ftol=1e-8))
    assert np.isfinite(opt.fun) and opt.success
    return np.stack([np.pad(z,(0,20-len(z))) for z in [mu,std,opt.x]])

def fit(table,i):
    path=model(i)
    if path.exists():
        assert np.load(path)['proof'].tolist()==sources(i)
        return
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    q,p,k,s,y=batches(i)
    r,c=np.where(~k)
    ix=table.index(q[r],p[r,c])
    w=np.stack([solve(table.channel(ix,t),s,y,k) for t in range(3)])
    save(path,w=w,q=q,proof=sources(i),seconds=time.perf_counter()-start,
         peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('tilt',i,'cold fit',len(q),flush=True)
    pace()

def choose(table,params,q,p,k,s,prev,active):
    r,c=np.where(~k)
    ix=table.index(q[r],p[r,c])
    pack=[s.copy()]
    for t,coef in enumerate(params):
        x=table.channel(ix,t)
        center,std,w=coef[:,:x.shape[1]]
        z=s.copy()
        z[r,c]+=((x-center)/std).clip(-5,5)@w
        pack.append(z)
    values=np.stack(pack)
    assert np.isfinite(values).all()
    ordered=np.argsort(-np.where(k[None],-np.inf,values),axis=2,kind='stable')[:,:,:10]
    y=np.broadcast_to(prev,(len(pack),*prev.shape)).copy()
    u,v=np.where(~active)
    slots=(~active).cumsum(1)[u,v]-1
    y[:,u,v]=p[u,ordered[:,u,slots]]
    assert np.array_equal(y[0],prev) and (np.diff(np.sort(y,axis=2),axis=2)>0).all()
    return y,values

def apply(table,v,replay):
    a=np.load(slate(v))
    q,p,k=[a[z] for z in ('q','p','k')]
    g,_,tr,b,h=design()
    z=np.load(combined(v))
    assert z['tags'].tolist()==TAGS and z['primary']==PRIMARY
    assert np.array_equal(q,z['q']) and np.array_equal(q,np.tile(tr,2))
    prev=z['pred'][TAGS.index(PRIMARY)]
    assert sha(graph(v))==read(graph(v).parent/'result.json')[v]['source']
    s=np.load(graph(v))['raw'][-1]
    active=np.zeros(prev.shape,bool)
    for name,ix in zip(V,np.split(np.arange(len(q)),2)):
        for j in range(8):
            t=ix[h[q[ix]]==j]
            active[t]=np.isin(prev[t],g[np.load(source(name,j))['bank']])
    dest=out(v)
    if dest.exists():
        old=np.load(dest)
        assert old['proof'].tolist()==proof(v)
        if not replay:return
    else:assert not replay
    start=time.perf_counter()
    pred=np.empty((4,*prev.shape),'i')
    values=np.empty((4,*s.shape),'f')
    for i in range(4):
        m=np.load(model(i))
        assert not np.isin(g[m['q']],g[tr[b[tr]==i]]).any()
        ix=np.flatnonzero(b[q]==i)
        for j in range(0,len(ix),300):
            r=ix[j:j+300]
            args=(q[r],p[r],k[r],s[r],prev[r],active[r])
            y,f=choose(table,m['w'],*args)
            if not j:
                t,u=choose(table,m['w'],*(a[:1] for a in args))
                assert np.array_equal(t,y[:,:1])
                np.testing.assert_allclose(u,f[:,:1],atol=1e-5)
            pred[:,r]=y
            values[:,r]=f
    assert (pred[:,active]==prev[active]).all()
    if replay:
        assert np.array_equal(old['pred'],pred)
        np.testing.assert_allclose(old['values'],values,atol=1e-5)
    else:
        save(dest,q=q,pred=pred,values=values,names=NAMES,proof=proof(v),active=active,
             seconds=time.perf_counter()-start,commit=commit())
    print('locked',v,sha(dest)[:12],flush=True)

def run(replay):
    table=Table()
    for i in range(4):
        if replay:assert model(i).exists()
        fit(table,i)
    for v in ROUTES:apply(table,v,replay)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--replay' in sys.argv)
