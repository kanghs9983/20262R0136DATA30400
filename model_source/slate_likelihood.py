"""Join two partial categorical forecasts by maximum conditional likelihood.
The predictions on either support are conditional, not zeros on missing items.
No query labels, test data or fit parameters are used by the estimator.
"""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from fusion_benchmark import prior
from omitted_gate import OUT,ROOT,LOCAL,VIEWS,record,champion,ranks,difference
import time,json
C=ROOT/'v498_support'
C.mkdir(exist_ok=True)
CMD='python selection_transfer.py && python slate_likelihood.py'
def fit(a,b):
    # Minimize KL(a||z[A]) + KL(b||z[B]) with z[S] the renormalized
    # restriction. The likelihood equations conserve the mass placed on the
    # overlap by each source. For the union, fix that common mass to one.
    shared=(a>0)&(b>0)
    area=lambda x:(x*shared).sum(1,keepdims=True)
    x,y=area(a),area(b)
    assert (x>0).all() and (y>0).all()
    z=np.where(shared,(a+b)/(x+y),a/x+b/y)
    grad=z*(a>0)*x+z*(b>0)*y-a-b
    assert np.abs(grad).max()<1e-6
    np.testing.assert_allclose(area(z),1,atol=1e-6)
    return z/z.sum(1,keepdims=True)

def predictions(v,ids,market):
    file=C/f'{market}_{v}.npz'
    if file.exists():
        h=np.load(file);assert np.array_equal(h['ids'],ids)
        return h
    a,l,r=prior(v,ids)
    m=np.load(OUT/f'{market}_{v}.npz')
    b=m['p']
    L=np.where(a>=0,l,0.).astype('d')
    R=np.where(a>=0,r,0.).astype('d')
    assert (L>=0).all() and (R>=0).all()
    # The archive heads are closely related. They constitute a single vote.
    alpha=np.sqrt(L*R)
    alpha/=alpha.sum(1,keepdims=True)
    beta=softmax(m['s'].astype('d'),1)
    assert (alpha.sum(1)>.99).all() and (beta>0).all()
    # Nothing below indexes the catalog with padding. Include the last real
    # product even when there is an archive sentinel on the same query.
    u=np.sort(np.column_stack([a,b]),axis=1)
    repeat=np.column_stack([np.zeros(len(a),bool),np.diff(u,axis=1)==0])
    u[repeat|(u<0)]=50000
    u.sort(axis=1)
    u=u[:,:(u!=50000).sum(1).max()]
    x,y=np.zeros_like(u,dtype='d'),np.zeros_like(u,dtype='d')
    for i in range(len(a)):
        ok=a[i]>=0
        assert len(np.unique(a[i,ok]))==ok.sum()
        x[i,np.searchsorted(u[i],a[i,ok])]=alpha[i,ok]
        y[i,np.searchsorted(u[i],b[i])]=beta[i]
    assert np.allclose(x.sum(1),1) and np.allclose(y.sum(1),1)
    z=fit(x,y)
    np.savez(file,ids=ids,u=u,x=x.astype('f'),y=y.astype('f'),z=z.astype('f'))
    return np.load(file)
def lookup(p,u,x):
    # Each row sorted in the template, invalid entries at its end.
    ix=np.array([np.searchsorted(s,t) for s,t in zip(u,p)])
    ix=np.minimum(ix,u.shape[1]-1)
    return np.where(np.take_along_axis(u,ix,1)==p,np.take_along_axis(x,ix,1),0.)
def analyze(v,z,anchor,g):
    u=z['u'];x=z['x'];y=z['y']
    def mask(d):
        return np.where(d==0,0,1)
    def flags(t):
        return mask(lookup(t,u,x))+2*mask(lookup(t,u,y))
    a=flags(anchor)
    on=flags(g[:,None])[:,0]
    return dict(support=['neither','archive','fresh','both'],
       old_slots=np.bincount(a.ravel(),minlength=4).tolist(),
       protected_hits=np.bincount(on[ranks(anchor,g)<=10],minlength=4).tolist(),
       old_misses=np.bincount(on[ranks(anchor,g)>10],minlength=4).tolist(),
       union_oracle=float((on>0).mean()),mean_length=float((u<50000).sum(1).mean()))
def run():
    ids,g,a,_=champion()
    rank={};detail={}
    t=time.perf_counter()
    for v in VIEWS:
        source=predictions(v,ids,'v485_joint_market')
        p=np.take_along_axis(source['u'],np.argsort(-source['z'],axis=1,kind='stable')[:,:300],1)
        assert (p!=50000).all()
        rank[v]=p
        detail[v]=analyze(v,source,a[v],g)
        print(v,detail[v],flush=True)
    record('v498_support',rank,CMD,'Conditional likelihood on partial categorical supports',
           dict(seconds=time.perf_counter()-t,scope='cached paired forecasts and support mapping'),detail)
if __name__=='__main__':
    with threadpool_limits(3):run()
