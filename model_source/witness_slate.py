"""Conditional choice on mirrored slates. No change to warm positions or counts.
The likelihood is defined within the cold list, conditional on one cold choice.
Five-fold terminology is deliberately avoided: the two masks are repeated views.
"""
import time,subprocess
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from witness_tensor import ROOT,FILE,design,save,sha,threadpool_limits
from witness_signal import Pair
from witness_mirror import path,validate,NEST
from scope_residual import collect,D
from nest_replay import training

TAGS=['sibling_map','mean','diagonal','distinct','deranged']
AXES=[[],[0],[0,1],[0,1,2],[0,1,3]]
LOCK=ROOT/'choices.npz'
ROUTES=['race','link']

def mirror(i):
    block=training(i)[1]
    q,p,s,k=block
    g,f,tr,b,h=design()
    z=np.full_like(s,np.nan)
    inputs=[]
    elapsed=peak=0.
    for u in range(8):
        if u//2==i:continue
        train,ev=validate(i,u,block)
        a=np.load(path(i,u))
        assert a['source']==sha(NEST/f'outer{i}_learn{u//2}.npz')
        assert a['model']==sha(path(i,u).with_suffix('.pt'))
        assert np.array_equal(a['train'],train)
        expected=(p[h[q]==(u^1)]==g[train,None]).any(1)
        assert np.array_equal(np.sort(a['seen']),np.flatnonzero(expected))
        ix=h[q]==u
        assert np.array_equal(a['q'],ev)
        for key,d in [('p',p),('k',k),('base',s)]:
            assert np.array_equal(a[key],d[ix])
        z[ix]=a['score']
        inputs.append(sha(path(i,u)))
        elapsed+=float(a['seconds']+a['infer'])
        peak=max(peak,float(a['peak']))
    assert np.isfinite(z).all()
    return q,p,k,z,inputs,elapsed,peak

def features(s,k,x):
    # condition on observed disagreement and relative confidence, with
    # independent centers for the prediction from title and catalog.
    assert x.shape==(*s.shape,2,4)
    x=x.swapaxes(-2,-1)
    w=(~k)/(~k).sum(1,keepdims=True).clip(min=1)
    dif=x-(x*w[:,:,None,None]).sum(1,keepdims=True)
    gap=np.maximum(-6.,s-np.where(k,-np.inf,s).max(1)[:,None]).clip(max=0)
    high=np.sort(np.where(k,-np.inf,s),axis=1)[:,-2:].clip(min=-50)
    margin=(high[:,1]-high[:,0]).clip(0,6)
    terms=np.concatenate([dif,dif*gap[:,:,None,None],dif*margin[:,None,None,None]],-1)
    terms[k]=0
    return terms.astype('f')

def estimate(s,k,z,y,arms):
    # The only parameters are fitted by conditional likelihood. No selection
    # by observed held recall or held calibration.
    use=(y&~k).any(1)&((~k).sum(1)>1)
    valid=~k[use]
    d=z[use][:,:,arms,:].reshape(*valid.shape,-1).astype(float)
    scale=np.sqrt(np.mean(d[valid]**2,axis=0)).clip(min=1.e-7)
    d/=scale
    a=np.concatenate([s[use,:,None],d],2)
    assert np.all(np.isfinite(a))
    y=y[use]
    # Quadratic penalty on contribution size, no penalty on base temperature.
    def loss(b):
        val=np.where(valid,a@b,-np.inf)
        t=logsumexp(val,axis=1)
        e=np.exp(val-t[:,None])-y
        value=t.sum()-val[y].sum()+8.*(b[1:]@b[1:])
        grad=np.einsum('ij,ijk->k',e,a)
        grad[1:]+=16.*b[1:]
        return value,grad
    opt=minimize(loss,np.r_[1.,np.zeros(len(scale))],jac=True,method='L-BFGS-B',
                 bounds=[(.05,None)]+[(None,None)]*len(scale),
                 options=dict(ftol=1.e-10,maxiter=125))
    assert opt.success and np.isfinite(opt.fun)
    return opt.x[0],(opt.x[1:]/scale).reshape(len(arms),-1)

def order(s,k):
    return np.argsort(-np.where(k,-np.inf,s),axis=1,kind='stable')

def preserve(s,k,z):
    incumbent=np.argsort(-s,1,kind='stable')
    changed=incumbent.copy()
    cold=~np.take_along_axis(k,incumbent,1)
    ranked=order(z,k)
    changed[cold]=ranked[np.arange(k.shape[1])<(~k).sum(1,keepdims=True)]
    assert np.array_equal(np.take_along_axis(k,changed,1),~cold)
    assert np.array_equal(changed[~cold],incumbent[~cold])
    assert np.all(np.sort(changed,1)==np.arange(k.shape[1]))
    return changed

def lock():
    if LOCK.exists():return
    pair=Pair()
    g,f,tr,b,h=design()
    data=[collect('sibling_map',tag)[:2] for tag in ROUTES]
    q=data[0][0][0]
    shape=(len(ROUTES),len(TAGS),len(q),50)
    orders=np.full(shape,-1,'i2')
    logits=np.full(shape,np.nan,'f')
    params=np.zeros((4,len(TAGS),25),float)
    sources=[]
    timings=[];peak=0.
    for i in range(4):
        req,p,k,s,keys,elapsed,mb=mirror(i)
        sources.extend(keys)
        peak=max(peak,mb)
        t=time.perf_counter()
        y=p==g[req,None]
        ix=b[q]==i
        assert not np.intersect1d(g[req],g[q[ix]]).size
        z=features(s,k,pair.score(req,p))
        fits=[]
        for j,arm in enumerate(AXES):
            fit=estimate(s,k,z,y,arm) if j else (1.,None)
            fits.append(fit)
            params[i,j,0]=fit[0]
            if j:params[i,j,1:1+fit[1].size]=fit[1].flatten()
        seconds=time.perf_counter()-t
        t=time.perf_counter()
        for route,((row,items,known,_),s0) in enumerate(data):
            assert np.array_equal(row,q)
            prior,mask=s0[ix],known[ix]
            value=features(prior,mask,pair.score(q[ix],items[ix,:50]))
            for j,arm in enumerate(AXES):
                beta,w=fits[j]
                v=prior.copy()
                if j:
                    v+=np.einsum('ijkl,kl->ij',value[:,:,arm,:],w)/beta
                assert np.array_equal(v[mask],prior[mask])
                orders[route,j,ix]=preserve(prior,mask,v)
                logits[route,j,ix]=v
        timings.append([elapsed,seconds,time.perf_counter()-t])
        print('outer',i,'natural',int((y&~k).any(1).sum()),'fit',round(seconds,1),flush=True)
    assert np.isfinite(logits).all() and (orders>=0).all()
    save(LOCK,q=q,logits=logits,orders=orders,params=params,labels=TAGS,sources=sources,
         predictor=sha(FILE),timings=timings,peak=peak,readers=[sha(D/f'sibling_map{i}.npz') for i in range(4)],
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
if __name__=='__main__':
    with threadpool_limits(2):lock()
