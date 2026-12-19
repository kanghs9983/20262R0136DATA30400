"""Fit two conditional partition laws on training products only. Correction
is the log ratio of seeing the actual assignment among ten possible cuts,
conditional on a highly scored true vs false memory candidate."""
import time,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
import torch
from foreign_packet import (D,MAP,TRANSFER,RESULT,V,source,save,commit,design,
                            sha,threadpool_limits,folds,leaders)
from foreign_integral import compute,describe,directions

LOCK=D/'trained.npz'
TAGS=['combined','symmetric','reverse','anchored']

def recover():
    a=np.load(MAP)
    assert a['proof'].tolist()==source()
    x=np.load(TRANSFER)
    z=np.load(RESULT)
    assert z['digest']==a['packet']==sha(TRANSFER)
    v=z['ratio']
    assert v.shape==(len(x),10,3) and np.isfinite(v).all()
    i=np.linspace(0,len(x)-1,35,dtype=int)
    test=compute(describe(torch.from_numpy(x[i])),directions('cpu')).numpy()
    np.testing.assert_allclose(test,v[i],atol=.00002,rtol=.00002)
    print('T4',sha(RESULT)[:16],'CPU replay',float(abs(test-v[i]).max()),flush=True)
    idx=a['restore']
    assert np.array_equal(np.sort(idx),np.arange(len(x)))
    return dict(a),v[idx],a['correct']

def solve(x,c):
    # Fit a separate concentration for each mechanism using the ten-way
    # log score. The wrong rows are NOT assigned a synthetic uniform outcome.
    a=x.astype(float)
    obs=a[np.arange(len(a)),c].sum(0)
    def obj(u):
        z=a*u
        return (logsumexp(z,1).sum()-obs@u+2*u@u,
                (a*softmax(z,1)).sum((0,1))-obs+4*u)
    result=minimize(obj,np.zeros(3),jac=True,method='L-BFGS-B',options={'ftol':1.e-11})
    assert result.success
    return result.x

def estimate(x,cut,y):
    return np.stack([solve(x[mask],cut[mask]) for mask in [~y,y]])

def ratio(x,c,w):
    a=x.astype(float)*w[:,None,None,:]
    prob=a[:,np.arange(len(x)),c]-logsumexp(a,2)
    return prob[1]-prob[0]

def train(i,q,p,k,s,a,v,c):
    g,_,tr,b,_=design()
    assert np.array_equal(np.sort(q),np.repeat(tr[b[tr]!=i],2))
    ix=a[str(i)+'_at']
    w=a[str(i)+'_first']
    assert np.array_equal(w,np.take_along_axis(p,leaders(p,k,s),1))
    assert not np.isin(np.r_[g[q],w.ravel()],g[tr[b[tr]==i]]).any()
    assert np.array_equal(q,a[str(i)+'_row'])
    assert np.array_equal(a['keys'][ix]%50000,w)
    y=w==g[q,None]
    assert np.unique(q[y.any(1)]).size==y.sum()
    train=v[ix]
    cut=c[ix]
    # Cross-fit the strength of evidence for competition WITHIN the warm
    # group. Both views of an excluded product remain outside the locator.
    cv=np.full((*w.shape,3),np.nan)
    for j in np.unique(b[q]):
        valid=b[q]==j
        u=estimate(train[~valid],cut[~valid],y[~valid])
        cv[valid]=ratio(train[valid].reshape(-1,10,3),cut[valid].flatten(),u).reshape(-1,10,3)
    assert np.isfinite(cv).all()
    mask=y.any(1)
    warm=np.take_along_axis(s,leaders(p,k,s),1)[mask].astype(float)
    signal=cv[mask]
    labels=y[mask].astype(float)
    def objective(params):
        x=warm[:,:,None]*params[:3]+signal*params[3:]
        err=softmax(x,axis=1)-labels[:,:,None]
        grad=np.r_[(err*warm[:,:,None]).sum((0,1)),(err*signal).sum((0,1))]
        prior=params-np.r_[np.ones(3),np.zeros(3)]
        return (logsumexp(x,1).sum()-x[y[mask]].sum()+8*prior@prior,grad+16*prior)
    opt=minimize(objective,np.r_[np.ones(3),np.zeros(3)],jac=True,method='L-BFGS-B',
                 bounds=[(.05,None)]*3+[(0.,None)]*3,options={'ftol':1.e-11})
    assert opt.success
    return estimate(train,cut,y),opt.x[3:]

def fit(verify):
    start=time.perf_counter()
    a,v,c=recover()
    g,_,tr,b,_=design()
    curves=[];scale=[]
    data={}
    for n,q,p,k,s in folds():
        if n.isnumeric():
            co,amp=train(int(n),q,p,k,s,a,v,c)
            curves.append(co);scale.append(amp)
            print('fold',n,'scales',amp.round(3),flush=True)
            trained=time.perf_counter()
        else:
            ix=a[n+'_at'][:,10:]
            assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(q,a[n+'_row'])
            d=np.full((len(q),10,3),np.nan)
            for i in range(4):
                use=b[q]==i
                at=ix[use].ravel()
                d[use]=ratio(v[at],c[at],curves[i]).reshape(-1,10,3)*scale[i]
            assert np.isfinite(d).all()
            data[n]=d.transpose(2,0,1)
            data[n+'_first']=np.sort(-np.where(k,s,-np.inf),axis=1)[:,:10]*-1
            data[n+'_items']=a['keys'][ix]%50000
    data.update(co=np.stack(curves),scale=np.stack(scale),source=[sha(RESULT),sha(MAP)])
    if LOCK.exists():
        z=np.load(LOCK)
        for key,x in data.items():
            if key=='source':assert x==z[key].tolist()
            else:np.testing.assert_allclose(z[key],x,atol=1.e-7)
    else:
        assert not verify
        save(LOCK,**data,fit=trained-start,apply=time.perf_counter()-trained,commit=commit())
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):fit('--verify' in sys.argv)
