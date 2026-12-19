"""Transfer new evidence only across a pair compared by every witness.
Fit only on disjoint development groups. Old priors are frozen offline vetoes.
"""
import numpy as np,time,json
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from exchange_benchmark import OUT as EX,DEV,N,LOCAL,ROOT
from conditional_era import panel,sort
from template_calendar import OUT as CLOCK,score
from absent_terms import OUT as TERM,Emissions,G
from v379_benchmark import OUT,champion,ranks,difference,VIEWS,record
from fusion_benchmark import prior
from choice_fusion import lookup
DEST=TERM/'full'
DEST.mkdir(exist_ok=True)
CMD='python consent_fusion.py'

def cache():
    model=Emissions()
    clock=np.load(CLOCK/'honest.npz')
    for dev in [True,False]:
        for v in VIEWS:
            path=DEST/f'{v}_{dev}.npz'
            if path.exists():continue
            start=time.perf_counter()
            p,f,e=panel(dev,v)
            q=N+(0 if dev else DEV)+np.arange(len(p))
            seen=f[:,:,0].astype(bool)
            terms=model(p,q)
            dates=score(clock,p,q)
            h=np.dstack([terms,dates])
            # Separate slopes. Never assume equal evidential mass in the two populations.
            z=np.concatenate([h*flag[:,:,None] for flag in [~seen,seen]],2).astype('f')
            assert np.isfinite(z).all()
            np.savez(path,p=p,x=z,seconds=time.perf_counter()-start)
            print('features',v,dev,round(time.perf_counter()-start,2),flush=True)

def features(dev,v):
    p,f,e=panel(dev,v)
    a=np.load(DEST/f'{v}_{dev}.npz')
    assert np.array_equal(p,a['p'])
    return p,f,e,a['x']

def estimate(base,x,y):
    valid=y.any(1)
    s=base[valid];labels=y[valid];a=x[valid].astype('d')
    def fn(w):
        b=s+a@w
        return logsumexp(b,1).sum()-b[labels].sum()+4*w@w,np.einsum('ij,ijk->k',softmax(b,1)-labels,a)+8*w
    res=minimize(fn,np.zeros(a.shape[-1]),jac=True,method='L-BFGS-B',bounds=[(0,None)]*a.shape[-1])
    assert res.success
    return res.x

def fit():
    cachefile=DEST/'coefficients.npz'
    if cachefile.exists():return np.load(cachefile)
    t=time.perf_counter()
    p,f,e,x=[np.vstack(z) for z in zip(*[features(True,v) for v in VIEWS])]
    g=np.tile(G[N:N+DEV],2)
    y=p==g[:,None]
    a=np.load(EX/'weights.npz')
    c=np.load(ROOT/'v361_policy/conditional.npz')
    fold=a['fold']
    assert np.array_equal(fold[:DEV],fold[DEV:])
    # The v375 dev slate was stored through a float32 buffer. Match its
    # precision in both arms, including ties below rank ten.
    weights=[];old=np.empty(p.shape,'f');new=np.empty_like(old)
    for j in range(5):
        hold=fold==j
        assert not np.intersect1d(g[hold],g[~hold]).size
        base=f@a['fold_weights'][j]+e@c['weights'][j]
        w=estimate(base[~hold],x[~hold],y[~hold])
        old[hold]=base[hold];new[hold]=base[hold]+x[hold]@w
        weights.append(w)
    assert np.array_equal(sort(p,old),c['dev'])
    w=estimate(f@a['beta']+e@c['theta'],x,y)
    oldrank=sort(p,old);newrank=sort(p,new)
    lp=lambda z:np.where(y.any(1),(y*z).sum(1)-logsumexp(z,1),np.nan)
    np.savez(cachefile,w=w,folds=weights,base=oldrank,pred=newrank,
             gain=lp(new)-lp(old),train=time.perf_counter()-t)
    print('coefficients',w.round(4),flush=True)
    return np.load(cachefile)

def consent(anchor,p,base,terms,clock,heads):
    # Only tail members compared by both legacy judges may be displaced.
    full=base+terms+clock
    top=sort(p,full)[:,:10]
    tail=anchor[:,5:]
    pair=np.column_stack([tail,top])
    def diff(a):return a[:,None,5:]-a[:,:5,None]
    fresh=~(top[:,:,None]==anchor[:,None,:]).any(2)
    # Require both single-channel augmentations, full joint score and both
    # frozen priors to independently prefer the same replacement.
    margins=[diff(lookup(pair,p,z)) for z in [base+terms,base+clock,full]]
    for z in heads[1:]:
        prob=lookup(pair,heads[0],z)
        margins.append(diff(np.log(np.where(prob>0,prob,np.nan))))
    support=np.minimum.reduce(margins)
    strength=diff(lookup(pair,p,terms+clock))
    allowed=fresh[:,None,:]&(support>0)&(strength>0)
    value=np.where(allowed,support,-np.inf)
    ix=np.flatnonzero(allowed.any((1,2)))
    a,b=np.divmod(value[ix].reshape(len(ix),50).argmax(1),10)
    y=anchor.copy()
    y[ix,5+a]=top[ix,b]
    assert ((y!=anchor).sum(1)<=1).all() and np.array_equal(y[:,:5],anchor[:,:5])
    return y,dict(nominated=int(fresh.sum()),compared=int((fresh[:,None,:]&np.isfinite(support)).sum()),
                  eligible_pairs=int(allowed.sum()),swaps=len(ix))

def run():
    if (OUT/'v393_consent.json').exists():return
    cache()
    z=fit();w=z['w']
    ids,g,a,_=champion()
    t=time.perf_counter()
    preds={};votes={};diagnosis={};controls={}
    calibration=np.load(EX/'weights.npz')['beta']
    theta=np.load(ROOT/'v361_policy/conditional.npz')['theta']
    for n,v in enumerate(VIEWS):
        p,f,e,x=features(False,v)
        sl=slice(n*DEV,(n+1)*DEV)
        base=f@calibration+e@theta
        ctrl=sort(p,base)
        assert np.array_equal(ctrl,np.load(EX/'v375_conditional.npz')[v])
        tick=x[:,:,2]*w[2]+x[:,:,5]*w[5]
        terms=x[:,:,:2]@w[:2]+x[:,:,3:5]@w[3:5]
        preds[v]=sort(p,base+terms+tick)
        old,new=[ranks(y[sl],G[N:N+DEV]) for y in [z['base'],z['pred']]]
        r,b,ref=[ranks(y,g) for y in [preds[v],ctrl,a[v]]]
        diagnosis[v]=dict(dev=difference(new,old),dev_gain=float(np.nanmean(z['gain'][sl])),
            vs375=difference(r,b),novel=int(((r<=10)&(b>10)&(ref>10)).sum()))
        print(v,diagnosis[v],flush=True)
    record('v392_language',preds,CMD,'Task-only timeline and omissions with separate coverage slopes',
           dict(train=float(z['train']),seconds=time.perf_counter()-t,scope='cached evidence, paired slopes'),diagnosis)
    if np.nanmean(z['gain'])<=0:
        print('no transfer');return
    t=time.perf_counter()
    for v in VIEWS:
        p,f,e,x=features(False,v)
        base=f@calibration+e@theta
        tick=x[:,:,2]*w[2]+x[:,:,5]*w[5]
        terms=x[:,:,:2]@w[:2]+x[:,:,3:5]@w[3:5]
        votes[v],controls[v]=consent(a[v],p,base,terms,tick,prior(v,ids))
    record('v393_consent',votes,CMD,'One tail exchange by unanimous pairwise preference',
           dict(train=float(z['train']),seconds=time.perf_counter()-t,scope='cached experts, exchange'),controls)
    print(controls,flush=True)

if __name__=='__main__':
    with threadpool_limits(3):run()
