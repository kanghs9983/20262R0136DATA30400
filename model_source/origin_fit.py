"""Fit an origin-based likelihood ratio on the 24 product-omitted mirrors.
Condition on the amount of unmatched evidence, original score and displaced
control. Never fit a parameter to an outer result, archive or test list."""
import sys,time
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.optimize import minimize
from deep_records import train_rows,provenance,routes
from citation_test import Receiver,INDEX,sources,design,D,save,sha,commit,threadpool_limits
from citation_test import TEST,read,ROUTES,file
from deep_train import pace
from deep_route import lock,proof

def source(i):return D/f'inner_{i}.npz'
def out(n):return D/f'enter_{n}.npz'
def model(i):return D/f'origin_{i}.npz'
def collect(engine,q,p,k,s):
    parts=[]
    for j in range(0,len(q),48):
        sl=slice(j,j+48)
        x=engine.batch(q[sl],p[sl],k[sl],s[sl])
        if not j:np.testing.assert_allclose(x[:1],engine.batch(q[:1],p[:1],k[:1],s[:1]),atol=.0002,rtol=.001)
        parts.append(x)
    return np.vstack(parts)
def bank(tag):
    if type(tag)==int:return [sha(INDEX),*provenance(tag)]
    return [sha(INDEX),sha(lock(tag)),*proof()]
def gather():
    assert read(TEST)['advance'] and all(read(TEST)[n]['file']==sha(file(n)) for n in ROUTES)
    assert np.load(INDEX)['proof'].tolist()==sources()
    g,f,tr,b,_=design()
    engine=None
    for i in range(4):
        if source(i).exists():continue
        if engine is None:engine=Receiver()
        q,p,k,s,y=train_rows(i)
        assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
        assert (p[np.arange(len(y)),y]==g[q]).all()
        t=time.perf_counter()
        x=collect(engine,q,p,k,s)
        save(source(i),x=x,q=q,k=k,y=y,s=s,proof=bank(i),commit=commit(),seconds=time.perf_counter()-t)
        print('omitted fold',i,len(q),flush=True)
    if not all(out(n).exists() for n in ROUTES):
        if engine is None:engine=Receiver()
        for n,q,p,k,s,_ in routes():
            if out(n).exists():continue
            t=time.perf_counter()
            x=collect(engine,q,p,k,s)
            save(out(n),x=x,q=q,s=s,proof=bank(n),seconds=time.perf_counter()-t,
                 peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
            print('frozen predictors',n,flush=True)

def design_matrix(s,x):
    # Scale up the small cosine differences for optimizer conditioning.
    return np.concatenate([s[...,None],x*np.array([1.,10.,10.])],2)
def learn(a):
    z=design_matrix(a['s'],a['x'])
    k,y=a['k'],a['y']
    n=len(y)
    assert not k[np.arange(n),y].any()
    # Make optimization insensitive to arbitrary query-level offsets.
    x=z-z[np.arange(n),y][:,None]
    def objective(c):
        u=(x@c)
        u[k]=-np.inf
        norm=logsumexp(u,1)
        v=np.exp(u-norm[:,None])
        gradient=np.einsum('ij,ijk->k',v,x)
        return norm.sum()+.5*(c[1:]@c[1:]),gradient+np.r_[0.,c[1:]]
    weights=[]
    # The order separates chance centroid transfer from real origin evidence.
    for j in (2,3,4):
        res=minimize(objective,np.array([1.,0.,0.,0.]),method='L-BFGS-B',jac=True,
                     bounds=[(0,None),(None,None)]+[(0,None) if m<j else (0,0) for m in (2,3)],
                     options={'ftol':1.e-12})
        assert res.success and np.isfinite(res.fun)
        weights.append(res.x)
    return np.stack(weights)
def fit(verify):
    g,_,tr,b,_=design()
    for i in range(4):
        a=np.load(source(i))
        assert a['proof'].tolist()==bank(i)
        assert not np.intersect1d(g[a['q']],g[tr[b[tr]==i]]).size
        assert len(np.unique(g[a['q']]))==len(a['q'])
        t=time.perf_counter()
        coef=learn(a)
        if model(i).exists():
            r=np.load(model(i))
            np.testing.assert_allclose(r['coef'],coef,atol=1.e-6,rtol=0)
            assert r['source']==sha(source(i))
        else:
            assert not verify
            save(model(i),coef=coef,source=sha(source(i)),commit=commit(),seconds=time.perf_counter()-t)
        print('trained',i,'real/negative control',np.round([coef[2,3],coef[1,2]],4),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if '--verify' not in sys.argv:gather()
        fit('--verify' in sys.argv)
