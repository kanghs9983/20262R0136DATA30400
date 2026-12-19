"""Does reference verification add information after text and metadata?
Compare raw and catalog-conditioned verification on identical nominations.
The combination with v553 is checked separately before any historical replay.
"""
import time,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,ROOT,LOCAL,N,DEV,VIEWS,ranks,difference,record,champion
from omitted_gate import sort
from reference_verifier import T,run,save
from joint_readout import apply_to_slate
from full_shift import shifts
from type_protection import transitions

CMD='python reference_verifier.py && python verify_identity_gain.py'
KEYS=['v558_pairs','v559_identity']
JOINT=ROOT/'v553_joint'
def features(dev,kind,p):
    files=[np.load(T/f'{"dev" if dev else "held"}_{v}.npz') for v in VIEWS]
    assert np.array_equal(np.vstack([z['p'] for z in files]),p)
    scores=np.vstack([z['logits'][:,:,kind] for z in files])
    valid=np.isfinite(scores)
    # A constant on measured pairs estimates reference vs unindexed
    # prevalence. Unobserved and duplicated pairs have exactly zero update.
    return np.stack([np.where(valid,scores,0.),valid],2).astype('d')

def coefficients(x,z,y,tr):
    live=y.any(1)&tr
    x=x[live];z=z[live].astype('d');y=y[live]
    def fn(w):
        v=z+x@w
        err=softmax(v,1)-y
        return (.5*(logsumexp(v,1).sum()-v[y].sum())+4*w@w,
               .5*np.einsum('ij,ijk->k',err,x)+8*w)
    fit=minimize(fn,np.zeros(2),jac=True,method='L-BFGS-B',bounds=[(0,None),(None,None)])
    assert fit.success and np.isfinite(fit.x).all()
    return fit.x

def development():
    if all((OUT/(key+'.json')).exists() for key in KEYS):return
    z=np.load(ROOT/'v531_innovation/controls.npz')
    w=np.load(JOINT/'dev.npz')
    p=z['p'];g=np.tile(np.load(LOCAL/'layout.npz')['gold'][N:N+DEV],2)
    y=p==g[:,None];fold=z['fold'];b=z['base'].astype('d')
    assert np.array_equal(fold[:DEV],fold[DEV:])
    orig=sort(p,b);base=w['score'];joint=w['rank']
    assert np.array_equal(orig,np.load(OUT/'v484_joint.npz')['rank']) and np.array_equal(sort(p,base),joint)
    def ll(s):return (s*y).sum(1)-logsumexp(s,1)
    def parts(x):return dict(zip(VIEWS,np.split(x,2)))
    fitseconds=sum(float(np.load(T/f'fit{i}.npz')['seconds']) for i in range(4))
    infer=sum(float(np.load(T/f'dev_{v}.npz')['seconds']) for v in VIEWS)
    for arm,key in enumerate(KEYS):
        if (OUT/(key+'.json')).exists():continue
        x=features(True,arm,p)
        t=time.perf_counter()
        coef=[]
        for j,tb in enumerate(z['bases']):
            take=fold!=j
            assert not np.intersect1d(g[take],g[~take]).size
            coef.append(coefficients(x,tb,y,take))
        beta=coefficients(x,z['full'],y,np.ones(len(g),bool))
        elapsed=time.perf_counter()-t
        t=time.perf_counter()
        change=np.einsum('ijk,ik->ij',x,np.array(coef)[fold])
        score=b+change
        rank=sort(p,score)
        both=sort(p,base+change)
        sec=time.perf_counter()-t
        gain=ll(score)-ll(b);extra=ll(base+change)-ll(base)
        info={}
        for i,v in enumerate(VIEWS):
            sl=slice(i*DEV,(i+1)*DEV)
            valid=y[sl].any(1)
            def delta(r,s):return difference(ranks(r[sl],g[sl]),ranks(s[sl],g[sl]))
            info[v]=dict(vs484=delta(rank,orig),vs553=delta(both,joint),both_vs484=delta(both,orig),
                         gain=float(gain[sl][valid].mean()),joint_gain=float(extra[sl][valid].mean()))
        ok=all(f['vs484']['net']>0 and f['gain']>0 and f['vs553']['net']>0 and f['joint_gain']>0 for f in info.values())
        save(T/f'{key}.npz',score=score,rank=rank,combined=both,beta=beta,folds=coef)
        detail=dict(parts=info,beta=beta.tolist(),transfer=ok,fit_scope='shared four verifier fits and per-arm conditional extension')
        record(key,parts(rank),CMD,['Disjoint two vs three pair verifier on catalog-selected siblings',
               'Pair verifier conditioned on E5 large expected review directions'][arm],
               dict(train=fitseconds+elapsed,seconds=infer+sec,scope='shared training and disjoint reference features'),detail,
               dev=('v484_joint',parts(orig),fold[:DEV]))
        print('extra vs v553',[(q['vs553']['net'],round(q['joint_gain'],5)) for q in info.values()],
              'coefs',np.round(beta,4),'transfer',ok,flush=True)

def historical():
    key='v560_verified'
    if (OUT/(key+'.json')).exists():return
    info=[json.loads((OUT/(n+'.json')).read_bytes())['details'] for n in KEYS]
    arms=[i for i,z in enumerate(info) if z['transfer']]
    if not arms:return
    arm=max(arms,key=lambda i:sum(d['vs553']['net'] for d in info[i]['parts'].values()))
    run(False)
    ids,g,a,old=champion()
    t=time.perf_counter()
    raw=np.load(JOINT/'held.npz')
    b=raw['score']
    z=b+features(False,arm,raw['p'])@np.array(info[arm]['beta'])
    z+=logsumexp(b,1,keepdims=True)-logsumexp(z,1,keepdims=True)
    pred={};d={}
    for v,p,score in zip(VIEWS,np.split(raw['p'],2),np.split(z,2)):
        q,s,_,(_,_,shift)=shifts(v)
        assert np.array_equal(q,p)
        pred[v]=apply_to_slate(v,p,score,s,ids,a[v],old[v],shift)
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        d[v]=transitions(g,k,a[v],pred[v])
    sec=time.perf_counter()-t+sum(float(np.load(T/f'held_{v}.npz')['seconds']) for v in VIEWS)
    record(key,pred,CMD,'Joint confirmation with '+KEYS[arm],dict(seconds=sec,scope='reference verification plus market'),d)
if __name__=='__main__':
    with threadpool_limits(3):
        development()
        historical()
