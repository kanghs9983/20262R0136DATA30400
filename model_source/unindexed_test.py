"""OOF gate for predeclared unindexed likelihoods on a fixed 300 panel."""
import numpy as np,time
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from v522_benchmark import ROOT,LOCAL,N,DEV,OUT,VIEWS,record,difference,ranks
from reference_verifier import save
from omitted_gate import sort
from cold_neighborhood import correction

def blocks(dev):
    path=ROOT/'v531_innovation/controls.npz' if dev else ROOT/'v553_joint/held.npz'
    p=np.load(path)['p']
    k=[]
    for v,b in zip(VIEWS,np.split(p,2)):
        status=(np.load(ROOT/f'v310_exchange/dev_{v}.npz')['known'] if dev
                else np.load(LOCAL/'witness.npz')[v+'_reference'])
        k.append(status[b])
    return p,np.vstack(k)

def sources():
    z=np.load(ROOT/'v531_innovation/controls.npz')
    ref=np.load(ROOT/'v558_identity/v559_identity.npz')
    score=np.load(ROOT/'v553_joint/dev.npz')['score']+ref['score']-z['base']
    assert np.array_equal(sort(z['p'],score),ref['combined'])
    return z,score

def gate(key,dst,x,cmd,method,seconds,train=0.,details=None,*,reference=False,available=None):
    if (OUT/(key+'.json')).exists():return
    p,k=blocks(True)
    if reference:k=~k
    if available is not None:k=k|~available
    z,baseline=sources()
    assert p.shape==k.shape==x.shape and np.isfinite(x).all()
    fold=z['fold'];g=np.tile(np.load(LOCAL/'layout.npz')['gold'][N:N+DEV],2)
    assert np.array_equal(fold[:DEV],fold[DEV:])
    target=(p==g[:,None])
    old=sort(p,baseline)
    weights=[]
    t=time.perf_counter()
    for j in range(6):
        take=fold!=j
        assert not np.intersect1d(g[take],g[~take]).size
        # Never estimate even the scale using the fold to be scored.
        keep=take&(target&~k).any(1)
        base=(z['bases'][j] if j<5 else z['full'])[keep].astype('d')
        offsets=x[keep].astype('d')
        def fn(w):
            v=np.where(k[keep],-np.inf,base+offsets*w)
            return .5*(logsumexp(v,1).sum()-v[target[keep]].sum())+4*w*w
        fit=minimize_scalar(fn,method='bounded',bounds=(0,2))
        assert fit.success
        weights.append(float(fit.x) if fit.fun<fn(0) else 0.)
    duration=time.perf_counter()-t
    t=time.perf_counter()
    score=correction(baseline,x,k,np.array(weights)[fold,None])
    np.testing.assert_allclose(logsumexp(score,1),logsumexp(baseline,1),atol=1e-5)
    assert np.array_equal(score[k],baseline[k])
    new=sort(p,score)
    inference=time.perf_counter()-t
    gain=((score-baseline)*target).sum(1)
    info={}
    for i,v in enumerate(VIEWS):
        sl=slice(i*DEV,i*DEV+DEV)
        info[v]=dict(change=difference(ranks(new[sl],g[sl]),ranks(old[sl],g[sl])),
                     gain=float(gain[sl].mean()),active_support=int((target&~k)[sl].sum()))
    ok=bool(weights[-1]>0 and all(r['change']['net']>0 and r['gain']>0 for r in info.values()))
    save(dst/f'{key}.npz',weights=weights,score=score,x=x)
    def split(a):return dict(zip(VIEWS,np.split(a,2)))
    record(key,split(new),cmd,method,
        dict(train=train+duration,seconds=seconds+inference,scope='new signal and grouped recalibration on cached 300'),
        dict(views=info,transfer=ok,weights=weights,reference=reference,extra=details),
        dev=('v553_plus_v559',split(old),fold[:DEV]))
    print('development transfer',ok,[round(info[v]['gain'],6) for v in VIEWS],round(weights[-1],4),flush=True)
