"""Fit the mutually exclusive incumbent warm, incumbent cold, and
individual external events in one normalization on nested shadow slates."""
import sys,time
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize,minimize_scalar
from marginal_panel import (D,V,other,arrays,cache,prepare,design,take,save,commit,
                            sha,threadpool_limits)
from whole_nested import path,memory,evidence
from donor_seats import snapshot

def fitted(i):return D/f'choice_{i}.npz'
def who(i):return [(v,u) for v in V for u in range(8) if u//2!=i]
def provenance(i):
    return [sha(path(i,u,v)) for v,u in who(i)]+[sha(f) for v in V for f in (cache(v),other.datafile(v))]

def describe(block,features,tab):
    _,_,_,_,x,c=prepare(block,tab)
    return np.c_[x,c[0]],features[:,:,:26]

def training(i,tables):
    g,_,tr,b,h=design()
    out=[]
    for v in V:
        a=np.load(cache(v))
        for u,row in arrays(i,v,(a['keys'],a['values'])):
            if u//2==i:continue
            z=np.load(path(i,u,v))
            assert z['inputs'].tolist()==evidence(i,u,v)
            q,p,k,_,n,x=row
            bank=np.load(memory(i,u,v))['bank']
            assert not (b[q]==i).any() and not np.isin(g[bank],g[tr[b[tr]==i]]).any()
            assert np.array_equal(k,np.isin(p,g[bank])) and np.isin(n,g[bank]).all()
            X,Z=describe(z,x,tables[v])
            out.append((q,p,k,z['s'],n,X,Z))
    data=[np.concatenate(a) for a in zip(*out)]
    assert np.array_equal(np.sort(g[data[0]]),np.repeat(np.sort(g[tr[b[tr]!=i]]),2))
    return data

def normalize(x,axes):
    center=x.mean(axes,dtype='d')
    scale=x.std(axes,dtype='d').clip(.01)
    return center,scale,((x-center)/scale).clip(-5.,5.)

def fit(data):
    q,p,k,s,n,x,z=data
    g=design()[0][q,None]
    hit=p==g
    w,c=hit&k,hit&~k
    e=n==g
    keep=hit.any(1)|e.any(1)
    assert ((hit.sum(1)+e.sum(1))<=1).all()
    def temperature(ix,truth):
        a=np.where(ix,s,-np.inf)[truth.any(1)].astype('d')
        total=s[truth].sum(dtype='d')
        def obj(t):return logsumexp(a*t,axis=1).sum()-total*t
        result=minimize_scalar(obj,bounds=(.1,5.),method='bounded')
        assert result.success
        return result.x
    temp=[temperature(k,w),temperature(~k,c)]
    mu,sd,X=normalize(x[keep],0)
    center,scale,Z=normalize(z[keep],(0,1))
    X=np.c_[np.ones(len(X)),X]
    Z=np.ascontiguousarray(Z.reshape(-1,Z.shape[2]))
    y=w.any(1)[keep].astype(float)
    t=e[keep].astype(float)
    cols=X.shape[1]
    # Reference the aggregate old warm event, not a single warm item.
    # The warm intercept and distribution of outside items are estimated
    # together, so gains by outsiders must pay for displacing cold ones.
    def loss(theta):
        a,r,u=theta[:cols],theta[cols],theta[cols+1:]
        inside=X@a
        fresh=r+(Z@u).reshape(t.shape)
        anywarm=inside+np.logaddexp(0.,logsumexp(fresh,axis=1))
        norm=np.logaddexp(0.,anywarm)
        total=norm.sum()-inside@(y+t.sum(1))-(fresh*t).sum()
        err=np.exp(anywarm-norm)-y-t.sum(1)
        rerr=np.exp((inside-norm)[:,None]+fresh)-t
        grad=np.r_[X.T@err,rerr.sum(),Z.T@rerr.ravel()]
        penalty=np.r_[0.,np.full(cols-1,16.),0.,np.full(len(u),4.)]
        return total+penalty@theta**2,grad+2*penalty*theta
    theta=np.zeros(cols+1+Z.shape[1])
    theta[cols]=np.log(t.sum()/(t.shape[1]*y.sum()))
    rng=np.random.default_rng(304)
    u=rng.normal(size=len(theta));u/=np.linalg.norm(u)
    deriv=(loss(theta+1e-5*u)[0]-loss(theta-1e-5*u)[0])/2e-5
    np.testing.assert_allclose(deriv,loss(theta)[1]@u,rtol=1e-6,atol=1e-5)
    m=minimize(loss,theta,jac=True,method='L-BFGS-B',options=dict(maxiter=300))
    assert m.success and np.isfinite(m.x).all()
    return dict(q=q,temp=temp,mu=mu,sd=sd,center=center,scale=scale,
                inner=m.x[:cols],extra=m.x[cols:],counts=[w.sum(),c.sum(),e.sum(),(~keep).sum()])

def main(verify):
    tables={v:snapshot(v) for v in V}
    g,_,tr,b,h=design()
    for i in range(4):
        start=time.perf_counter()
        proof=provenance(i)
        if not fitted(i).exists():
            assert not verify
            out=fit(training(i,tables))
            save(fitted(i),**out,proof=proof,commit=commit(),seconds=time.perf_counter()-start)
        m=np.load(fitted(i))
        assert m['proof'].tolist()==proof and not np.isin(g[m['q']],g[tr[b[tr]==i]]).any()
        print(i,m['counts'].tolist(),m['temp'].round(3),round(float(m['seconds']),1),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main('--verify' in sys.argv)
