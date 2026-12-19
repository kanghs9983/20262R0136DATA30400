"""Re-estimate incremental effects against a fixed, multi-route development
model (not the catalog classifier). Separate fit/evaluation by product;
both simulations for each product are omitted together. No archive features."""
import time,json,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits
from exchange_benchmark import ROOT,OUT as EX,VIEWS,DEV,LOCAL,N,log,ranks
from audit_local_index import difference
from choice_fusion import lookup
from robust_trade import OUT

D=ROOT/'v348_neighbors'
CMD='python conditional_era.py'

def clocks(p,q):
    def get(z):
        return np.mean([s[p,y[q,None]] for s,y in zip(z['ll'],z['bucket'])],0)
    return get(np.load(D/'era.npz')),get(np.load(OUT/'residual.npz'))

def store_offset(p,wide,gap,precise=False):
    # v375 used integer scratch storage before ff02f18 made lookup padding-safe.
    # Keep that fitted convention explicit. v382 used the unrounded values.
    offset=lookup(p,wide,gap,fill=0.)
    return offset if precise else np.trunc(offset)

def panel(dev,v,precise=False):
    part='dev' if dev else 'held'
    pack=np.load(EX/f'panel_{part}_{v}.npz')
    p=pack['pool']
    a=np.load(D/'store_pair.npz')
    sl=slice(0,DEV) if dev else slice(DEV,None)
    known=(np.load(EX/f'dev_{v}.npz')['known'] if dev else np.load(LOCAL/'witness.npz')[v+'_reference'])
    q=(N if dev else N+DEV)+np.arange(len(p))
    offset=store_offset(p,a['pool'][sl],a['on'][sl]-a['off'][sl],precise)
    x=np.stack([*clocks(p,q),offset],2)*(~known[p])[:,:,None]
    return p,pack['x'],x

def fit(base,x,y):
    keep=y.any(1)
    s=base[keep];f=x[keep];m=y[keep]
    def objective(w):
        z=s+f@w
        return (logsumexp(z,axis=1).sum()-z[m].sum()+4*w@w,
                np.einsum('ij,ijk->k',softmax(z,axis=1)-m,f)+8*w)
    sol=minimize(objective,np.zeros(3),jac=True,method='L-BFGS-B',bounds=[(0,None)]*3)
    assert sol.success
    return sol.x

def sort(p,z):
    return np.take_along_axis(p,np.argsort(-z,axis=1,kind='stable'),1)

def run(precise=False):
    key='v382_precision' if precise else 'v375_conditional'
    if (EX/(key+'.json')).exists():return
    start=time.perf_counter()
    z=np.load(EX/'weights.npz')
    fold=z['fold']
    assert np.array_equal(fold[:DEV],fold[DEV:])
    truth=np.load(LOCAL/'layout.npz')['gold']
    target=np.tile(truth[N:N+DEV],2)
    p,f,x=[np.vstack(a) for a in zip(*[panel(True,v,precise) for v in VIEWS])]
    base=np.vstack([np.load(EX/f'utility_{v}.npz')['dev'] for v in VIEWS])
    y=p==target[:,None]
    before=base.copy();after=base.copy()
    start_fit=time.perf_counter()
    coeff=[]
    for k in range(5):
        val=fold==k
        assert not np.intersect1d(target[val],target[~val]).size
        # Use the same fitted nuisance model on both sides, not mixed OOF
        # training scores that would have been fitted on the validation fold.
        score=f@z['fold_weights'][k]
        np.testing.assert_allclose(score[val],base[val],atol=1e-5)
        a=fit(score[~val],x[~val],y[~val])
        coeff.append(a)
        after[val]=score[val]+x[val]@a
    theta=fit(f@z['beta'],x,y)
    sec=time.perf_counter()-start_fit
    pred={};details=dict(theta=theta.tolist(),folds=np.stack(coeff).tolist())
    name='precision.npz' if precise else 'conditional.npz'
    np.savez(OUT/name,theta=theta,weights=coeff,dev=sort(p,after),control=sort(p,before))
    print('effects',theta.round(3),flush=True)
    for j,v in enumerate(VIEWS):
        sl=slice(DEV*j,DEV*(j+1))
        change=difference(ranks(sort(p[sl],after[sl]),target[sl]),ranks(sort(p[sl],before[sl]),target[sl]))
        items,raw,extra=panel(False,v,precise)
        s=raw@z['beta']
        ref=sort(items,s)
        assert np.array_equal(ref,np.load(EX/'v310_choice.npz')[v])
        pred[v]=sort(items,s+extra@theta)
        m=truth[N+DEV:]
        details[v]=dict(development=change,vs310=difference(ranks(pred[v],m),ranks(ref,m)))
        if precise:
            prior=np.load(OUT/'conditional.npz')
            assert np.array_equal(prior['control'][sl],sort(p[sl],before[sl]))
            details[v]['dev_vs375']=difference(ranks(sort(p[sl],after[sl]),target[sl]),
                                               ranks(prior['dev'][sl],target[sl]))
            details[v]['vs375']=difference(ranks(pred[v],m),
                                            ranks(np.load(EX/'v375_conditional.npz')[v],m))
        print(v,details[v],flush=True)
    log(key,pred,CMD+(' --precise' if precise else ''),'Joint clock calibration, '+key,
        dict(train=sec,seconds=time.perf_counter()-start-sec,scope='five omitted blocks plus final estimate'),details,True)
if __name__=='__main__':
    with threadpool_limits(3):run('--precise' in sys.argv)
