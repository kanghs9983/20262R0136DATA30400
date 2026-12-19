"""v601-602. Transfer retrieval mistakes rather than nearby product identities.

A local kernel regression solves for 48 weights using only a bundle and
review-to-review geometry. Responses are (1) a catalog displacement and
(2) the signed difference between a product and its plausible impostors.
Both the positive and negative banks exclude the whole prediction block.
"""
import json,time
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import normalize
from large_geometry import route,original,read,search
from unindexed_test import blocks,gate
from reference_verifier import save
from v522_benchmark import N,DEV,ROOT,OUT
T=ROOT/'v601_contrast'
T.mkdir(exist_ok=True)
KEYS=['v601_local_map','v602_mistake']
CMD='python local_mistake_transfer.py'

def bank():
    x,d=original()
    train=read('fit',N)[0]
    g,group=route()
    return g,group,train,x,normalize(d-d.mean(0))

def fit(j,tr,group,g,r,y):
    f=T/f'bank{j}.npz'
    if not f.exists():
        t=time.perf_counter()
        assert (group[g[tr]]!=j).all() and len(np.unique(g[tr]))==len(tr)
        center=r[tr].mean(0)
        q=normalize(r[tr]-center)
        a=y[g[tr]]
        ids,s=search(q,a,32)
        # Leave out self and almost identical listings. Fixed temperature
        # regularizes the distribution of errors even for easy positives.
        sim=np.empty_like(s)
        for i in range(0,len(a),128):
            sl=slice(i,i+128)
            sim[sl]=np.einsum('nd,nkd->nk',a[sl],a[ids[sl]])
        mask=(ids!=np.arange(len(tr))[:,None])&(sim<.98)
        assert mask.any(1).all()
        wt=softmax(np.where(mask,24*s,-np.inf),axis=1)
        assert not wt[~mask].any()
        wrong=np.zeros_like(a)
        for i in range(0,len(a),128):
            sl=slice(i,i+128)
            wrong[sl]=np.einsum('ij,ijd->id',wt[sl],a[ids[sl]])
        err=a-wrong
        assert np.isfinite(err).all()
        save(f,tr=tr,center=center,err=err,seconds=time.perf_counter()-t)
        print('trained excluded block',j,len(tr),flush=True)
    z=np.load(f)
    assert np.array_equal(z['tr'],tr)
    return z

def project(query,q,values):
    ix,_=search(query,q,48)
    output=np.zeros((2,*query.shape),'f')
    for i in range(0,len(query),48):
        sl=slice(i,i+48)
        near=q[ix[sl]]
        # A quadratic kernel captures context-dependent directions. The
        # ridge term keeps nearly duplicate landmark sets well conditioned.
        gram=(near@near.transpose(0,2,1))**2
        gram+=np.eye(48,dtype='f')*.5
        target=(near@query[sl,:,None])**2
        w=np.linalg.solve(gram,target)[:,:,0]
        for j,val in enumerate(values):
            output[j,sl]=np.einsum('ij,ijd->id',w,val[ix[sl]])
    # An orthogonal perturbation cannot just rescale the base cosine.
    output-=query[None]*(output*query[None]).sum(2,keepdims=True)
    return output

def panels(dev):
    p,k=blocks(dev)
    path=T/('dev.npz' if dev else 'held.npz')
    if path.exists():
        f=np.load(path)
        assert np.array_equal(f['p'],p)
        return f
    g,group,r,x,y=bank()
    part=x[:DEV] if dev else x[DEV:]
    scores=np.zeros((2,*p.shape),'f')
    fit_seconds=seconds=0.
    for j in range(4):
        tr=np.flatnonzero(group[g]!=j)
        f=fit(j,tr,group,g,r,y)
        fit_seconds+=float(f['seconds'])
        start=time.perf_counter()
        q=normalize(r[tr]-f['center'])
        a=normalize(part-f['center'])
        pred=project(a,q,[y[g[tr]]-q,f['err']])
        rows,pos=np.where((group[p]==j)&~k)
        for l in range(0,len(rows),4096):
            sl=slice(l,l+4096)
            scores[:,rows[sl],pos[sl]]=24*np.einsum('hij,ij->hi',
                pred[:,rows[sl]%len(a)],y[p[rows[sl],pos[sl]]])
        seconds+=time.perf_counter()-start
        print('projected',j,round(seconds,1),flush=True)
    assert np.isfinite(scores).all() and np.all(scores[:,k]==0)
    assert (scores[:,~k].std(1)>1e-4).all()
    save(path,p=p,x=scores,train=fit_seconds,seconds=seconds)
    return np.load(path)

def run():
    if all((OUT/(k+'.json')).exists() for k in KEYS):return
    z=panels(True)
    for i,key in enumerate(KEYS):
        gate(key,T,z['x'][i],CMD,['Local kernel displacement, query-orthogonal',
            'Local projection of genuine retrieval mistakes against 32 rivals'][i],
            float(z['seconds']),float(z['train']),
            details=dict(landmarks=48,scope='shared regression for both responses'))
if __name__=='__main__':
    with threadpool_limits(3):run()
