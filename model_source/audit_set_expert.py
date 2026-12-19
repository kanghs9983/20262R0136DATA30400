"""Fit fusion weights only on the fixed 800 development products. Evaluation is paired."""
import time
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from fusion_benchmark import LOCAL,DIR,FRAG,VEC,VIEWS,prior,log,ranks
from local_postings import N,DEV
from orthogonal_fusion import components,stable_core,join
from paired_market import market

CMD='python conditional_slate_net.py && python audit_set_expert.py'
def weights(p,x):
    y=p[:DEV]==np.load(LOCAL/'layout.npz')['gold'][N:N+DEV,None]
    use=y.any(1)
    z=x[:DEV][use]
    def f(w):
        s=z@w
        return (logsumexp(s,1).sum()-s[y[use]].sum()+2*w@w,
            np.einsum('ij,ijk->k',softmax(s,1)-y[use],z)+4*w)
    fit=minimize(f,[1.,0.,0.],jac=True,method='L-BFGS-B',bounds=[(0,None)]*3)
    assert fit.success
    return fit.x

def complement(a,warm):
    tree=np.load(VEC/'grounded.npz')
    cat=np.load(FRAG/'dual.npz')
    out={}
    for v in VIEWS:
        cand=market(a[v],np.load(LOCAL/'witness.npz')[v+'_reference'],prior(v,a['qids']),
                    cat[v],cat[v+'_score'],tree[v],tree[v+'_score'],True)
        # Prefer the abstaining model. Price a fallback only on rows it did not edit.
        out[v]=np.where((warm[v]==a[v]).all(1)[:,None],cand,warm[v])
    return out

def run():
    a,warm,sub,prev=components()
    t=time.perf_counter()
    fallback=complement(a,warm)
    c=stable_core(a,sub,prev)
    log('v294_backfill',join(a,fallback,c),CMD,'v293 plus frozen v286 known-only fallback',
        dict(seconds=time.perf_counter()-t))
    p=np.load(DIR/'panel.npz')['pool'][N:]
    assert np.array_equal(sub,p[DEV:])
    y=np.load(LOCAL/'layout.npz')['gold'][N:]
    net=np.load(DIR/'slate_net.npz')
    control=np.load(DIR/'control.npz')['score']
    late=np.load(DIR/'late.npz')['score']
    x=np.stack([control,late-control,net['delta']],2)
    w=weights(p,x)
    ctrl=ranks(np.load(DIR/'late.npz')['rank'],y)
    print('dev weights',w)
    for tag,score in [('v295_set',control+net['delta']),('v295_mixture',x@w)]:
        rank=np.take_along_axis(p,np.argsort(-score,axis=1,kind='stable'),1)
        r=ranks(rank,y)
        detail={'weights':w.tolist()}
        for name,sl in [('dev',slice(0,DEV)),('historical',slice(DEV,None))]:
            after,before=r[sl]<=10,ctrl[sl]<=10
            detail[name]=dict(hits=int(after.sum()),vs_late=int(after.sum()-before.sum()),
                              new=int((after&~before).sum()),lost=int((before&~after).sum()))
        print(tag,detail)
        log(tag,dict.fromkeys(VIEWS,rank[DEV:]),CMD,'catalog slate only with deep set witness',
            dict(train=float(net['train']+net['offset_fit']),seconds=float(net['seconds']),peak=float(net['peak'])),detail)
    t=time.perf_counter()
    core=stable_core(a,sub,(x[DEV:,:,1:]@w[1:]))
    log('v296_mixed',join(a,warm,core),CMD,'v287 plus calibrated tree and set likelihood increments',
        dict(seconds=time.perf_counter()-t),dict(weights=w.tolist()))

if __name__=='__main__':
    with threadpool_limits(2):run()
