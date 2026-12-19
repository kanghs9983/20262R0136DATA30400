"""v311. Learn the return on switching two conflicting members using independent
development predictions. No historical anchor, feature or score is used during fitting.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax
from threadpoolctl import threadpool_limits
from exchange_benchmark import OUT,VIEWS,N,DEV,LOCAL,current,ranks,log
from choice_fusion import sources,prepare,lookup
from fusion_benchmark import prior

CMD='python exchange_risk.py'
def exchanges(v,dev,anchor,source,data,utility):
    # One proposal may displace only a tail member, but can cross the bank boundary.
    p=data['pool']
    order=np.argsort(-utility,1,kind='stable')[:,:10]
    cand=np.take_along_axis(p,order,1)
    pairs=np.column_stack([anchor[:,5:],cand])
    available=~(cand[:,:,None]==anchor[:,None,:]).any(2)
    left=lookup(pairs,p,utility)
    seen=np.isfinite(left)
    available&=seen[:,5:]
    def changes(z):return z[:,None,5:]-z[:,:5,None]
    score=np.where(seen,left,0.)
    def expand(x):return np.broadcast_to(x,(len(p),5,10))
    k=source['known'][pairs].astype('d')
    factors=[changes(score),changes(k),changes(score*k),changes(np.maximum(0,score)),
             expand(k[:,None,5:]),expand(k[:,:5,None])]
    # Paired strength, censoring and disagreement for each constituent judge.
    votes=[]
    for key in ['cat','wide','tree','neural']:
        z=lookup(pairs,source[key],source[key+'_score'])
        known=np.isfinite(z)
        s=np.where(known,z+5,0).clip(-5,8)
        both=known[:,None,5:]&known[:,:5,None]
        d=changes(s)
        votes.append(both&(d>0))
        factors.extend([d*both,changes(known.astype(float)),d*~both])
    factors.extend([sum(votes),expand(np.arange(5)[None,:,None]/4)])
    x=np.stack(factors,3)
    mask=seen[:,:5,None]&available[:,None,:]
    return pairs,x,mask

def training():
    xs=[];ys=[];groups=[];weights=[]
    g=np.load(LOCAL/'layout.npz')['gold'][N:N+DEV]
    for v in VIEWS:
        data=prepare(True,v)
        src=sources(True,v)
        s=np.load(OUT/f'utility_{v}.npz')['dev']
        for tag in ('cat','wide'):
            a=src[tag][:,:10]
            pairs,x,ok=exchanges(v,True,a,src,data,s)
            truth=pairs==g[:,None]
            plus=truth[:,None,5:]&ok
            minus=truth[:,:5,None]&ok
            # P(add correct | one endpoint correct) is exactly the sign of expected
            # net hits. Double misses have zero utility for either action.
            keep=plus|minus
            i,j,l=np.where(keep)
            xs.append(x[keep]);ys.append(plus[keep]);groups.append(i)
            weights.append(1/np.maximum(1,ok.sum((1,2))[i])**.5)
    a,y,grp,w=map(np.concatenate,[xs,ys,groups,weights])
    w=w/w.mean()
    return a,y,grp,w

def fit(a,y,grp,w):
    mu=a.mean(0);sd=np.maximum(a.std(0),.25)
    x=np.column_stack([np.ones(len(y)),((a-mu)/sd).clip(-5,5)])
    reg=np.r_[1.,np.full(a.shape[1],20.)]
    def objective(b):
        pred=x@b
        return (w@(np.logaddexp(0.,pred)-y*pred)+.5*reg@b**2,
                x.T@(w*(expit(pred)-y))+reg*b)
    opt=minimize(objective,np.zeros(len(reg)),jac=True,method='L-BFGS-B')
    assert opt.success
    prob=expit(x@opt.x)
    # Cluster the influence functions by product, not by pair or rendering.
    score=x*(w*(y-prob))[:,None]
    grad=np.zeros((DEV,len(reg)))
    np.add.at(grad,grp,score)
    inv=np.linalg.inv(x.T@(x*(w*prob*(1-prob))[:,None])+np.diag(reg))
    return mu,sd,opt.x,inv@(grad.T@grad)@inv

def decide(x,params):
    mu,sd,beta,cov=params
    h=((x-mu)/sd).clip(-5,5).reshape(-1,len(mu))
    z=np.column_stack([np.ones(len(h)),h])
    return [(s.reshape(x.shape[:3])) for s in (z@beta,np.sqrt(((z@cov)*z).sum(1).clip(min=0)))]

def assign(base,pairs,ok,utility,limit):
    result=base.copy()
    valid=ok&np.isfinite(utility)&(utility>0)
    allowed=np.where(valid,utility,-np.inf)
    for _ in range(limit):
        i=np.flatnonzero(np.isfinite(allowed).any((1,2)))
        if not len(i):break
        j,k=np.divmod(allowed[i].reshape(len(i),-1).argmax(1),10)
        result[i,5+j]=pairs[i,5+k]
        allowed[i,j,:]=-np.inf
        allowed[i,:,k]=-np.inf
    assert (np.diff(np.sort(result,1),axis=1)>0).all()
    return result

def cost(pairs,heads):
    pool,a,b=heads
    out=[]
    for z in [a,b]:
        s=lookup(pairs,pool,z)
        logp=np.log(np.where(s>0,s,np.nan))
        out.append(logp[:,:5,None]-logp[:,None,5:])
    return np.maximum(0.,np.maximum(*out))

def run():
    t=time.perf_counter()
    x,y,group,w=training()
    params=fit(x,y,group,w)
    meta=dict(positive=int(y.sum()),negative=int((~y).sum()),products=len(np.unique(group)))
    print('informative switch pairs',meta,flush=True)
    np.savez(OUT/'risk.npz',**dict(zip(['mu','sd','beta','cov'],params)))
    elapsed=time.perf_counter()-t
    ids,g,a=current()
    t=time.perf_counter()
    free={};safe={}
    for v in VIEWS:
        data=prepare(False,v);src=sources(False,v)
        s=np.load(OUT/f'utility_{v}.npz')['held']
        p,features,ok=exchanges(v,False,a[v],src,data,s)
        gain,err=decide(features,params)
        free[v]=assign(a[v],p,ok,gain-err,5)
        barrier=cost(p,prior(v,ids))
        safe[v]=assign(a[v],p,ok,gain-err-barrier,1)
        meta[v]=dict(active=int(ok.any((1,2)).sum()),direct=int((free[v]!=a[v]).sum()),protected=int((safe[v]!=a[v]).sum()))
        print(v,meta[v],flush=True)
    timing=dict(train=elapsed,seconds=time.perf_counter()-t,scope='both switch rules')
    log('v311_open',free,CMD,'development-trained net sign, cross-stratum 5-slot assignment',timing,meta)
    log('v311_protected',safe,CMD,'same net sign, one switch charged both frozen prior deficits',timing,meta)

if __name__=='__main__':
    with threadpool_limits(3):run()
