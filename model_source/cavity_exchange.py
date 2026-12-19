"""v312-v313. A partial matching posterior, without imposing distinct predictions.
Unlabelled, frozen task-only v310 scores provide the only cross-query messages.
Calibration labels are from the 800-product development block. The historical
priors can price a swap on their own row, never send messages to another row.
"""
import time
import numpy as np
from scipy.special import softmax,logsumexp,expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from choice_fusion import lookup,prepare
from exchange_benchmark import OUT,VIEWS,N,DEV,LOCAL,current,ranks,log
from fusion_benchmark import prior
from exchange_risk import assign

CMD='python cavity_exchange.py'
def calibrate():
    data=[prepare(True,v) for v in VIEWS]
    g=np.load(LOCAL/'layout.npz')['gold'][N:N+DEV]
    s=np.vstack([np.load(OUT/f'utility_{v}.npz')['dev'] for v in VIEWS]).astype('d')
    y=np.vstack([x['pool']==g[:,None] for x in data])
    z=np.where(y.any(1),y.argmax(1),s.shape[1])
    def objective(w):
        score=np.column_stack([w[0]*s,np.full(len(s),w[1])])
        return logsumexp(score,1).sum()-score[np.arange(len(s)),z].sum()+.5*w@w
    fit=minimize(objective,[1.,-3.],bounds=[(.1,3.),(-20.,20.)],method='L-BFGS-B')
    assert fit.success
    return fit.x

def cavity(p,s,w,steps=10):
    # Message to a query excludes its own contribution. A dummy option of
    # positive mass absorbs candidates that were omitted by all retrievers.
    a=np.exp(np.clip(s.astype('d')*w[0]-w[1],-30,30))
    price=np.zeros_like(a)
    for _ in range(steps):
        terms=a*np.exp(-price)
        rest=1+np.maximum(0.,terms.sum(1,keepdims=True)-terms)
        offer=a/rest
        total=np.bincount(p.ravel(),weights=offer.ravel(),minlength=50000)
        new=np.log1p(np.maximum(total[p]-offer,0.))
        error=np.max(np.abs(price-new))
        price=new
    return price,float(error)

def order(p,s):
    return np.take_along_axis(p,np.argsort(-s,1,kind='stable'),1)

def action(base,p,price,heads):
    items,a,b=heads
    strength=.5*(np.log(a.clip(1.e-15))+np.log(b.clip(1.e-15)))
    valid=(items>=0)&(a>0)&(b>0)
    raw=np.where(valid,strength,-np.inf)
    ranked=order(items,raw)
    # Price the next ten options under the historical judges before seeing any gold.
    extra=np.stack([u[~np.isin(u,row)&(u>=0)][:10] for u,row in zip(ranked[:,:32],base)])
    pair=np.column_stack([base[:,5:],extra])
    cost=lookup(pair,p,price)
    def diff(x):return x[:,None,5:]-x[:,:5,None]
    adjustment=-diff(cost)
    nominal=diff(lookup(pair,items,raw))
    change=nominal+adjustment
    # A competitor must more than halve the relative odds of keeping the incumbent.
    use=(adjustment>np.log(2.))&np.isfinite(change)&(change>0)
    return assign(base,pair,use,change,1)

def run():
    # With no competing query the adjustment must be exactly zero.
    test=np.array([[1,2],[3,4]])
    assert not cavity(test,np.ones_like(test),[1.,0.])[0].any()
    # Two queries, one possible product. Exact odds penalty is log(1 + other odds).
    assert np.allclose(cavity(np.array([[1],[1]]),np.log([[2.],[3.]]),[1.,0.])[0],np.log([[4.],[3.]]))
    t=time.perf_counter()
    w=calibrate()
    fit=time.perf_counter()-t
    ids,g,a=current()
    standalone={};swaps={};details={'calibration':w.tolist()}
    times=[0,0]
    for v in VIEWS:
        d=prepare(False,v)
        p=d['pool']
        s=np.load(OUT/f'utility_{v}.npz')['held']
        t=time.perf_counter()
        price,err=cavity(p,s,w)
        standalone[v]=order(p,s*w[0]-price)
        times[0]+=time.perf_counter()-t
        b,n=[ranks(x,g)<=10 for x in (order(p,s),standalone[v])]
        t=time.perf_counter()
        swaps[v]=action(a[v],p,price,prior(v,ids))
        times[1]+=time.perf_counter()-t
        details[v]=dict(change_vs_v310=[int((n&~b).sum()),int((b&~n).sum())],
            price_residual=err,edits=int((swaps[v]!=a[v]).sum()))
        print(v,details[v],flush=True)
        np.savez(OUT/f'cavity_{v}.npz',price=price)
    log('v312_cavity',standalone,CMD,'partial assignment, task-only unlabelled cohort with no-match state',
        dict(train=fit,seconds=times[0]),details,True)
    log('v313_compete',swaps,CMD,'one exchange under a factor-two change in availability odds',
        dict(train=fit,seconds=sum(times)),details)
if __name__=='__main__':
    with threadpool_limits(3):run()
