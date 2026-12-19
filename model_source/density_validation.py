"""Held-product tests for a timeline channel, controlling v371's existing evidence."""
import numpy as np,time
from scipy.special import logsumexp
from sklearn.model_selection import KFold
from template_calendar import G,OUT,N,DEV,score,threadpool_limits
from exchange_benchmark import ROOT,VIEWS,ranks
from format_era import evidence,weight,record
from v379_benchmark import record as log,champion,OUT as LEDGER,difference

CMD='python template_calendar.py && python density_validation.py'
D=ROOT/'v348_neighbors'
E=ROOT/'v361_policy'
def run(key='v386_density',source='density.npz',dest='calibration.npz',cmd=CMD):
    if (LEDGER/(key+'.json')).exists():return
    t=time.perf_counter()
    src=np.load(OUT/source)
    z=np.load(E/'v371_rank.npz')
    ref=np.load(D/'store_pair.npz')
    p=ref['pool'];s=ref['on']
    q=N+np.arange(len(p))
    g=G[q]
    assert len(g)==DEV+4000 and not np.intersect1d(G[:N],g).size
    order=lambda a:np.take_along_axis(p,np.argsort(-a,axis=1,kind='stable'),1)
    x=np.stack([evidence(np.load(f),p,q) for f in [D/'era.npz',E/'residual.npz']],2)
    base=s+z['delta']
    assert np.array_equal(order(base),z['rank'])
    inc=score(src,p,q)
    assert np.isfinite(inc).all()
    weights=np.zeros(len(p))
    # Keep the existing conditional scores fixed. Calibrate only on other products.
    for fit,val in KFold(5,shuffle=True,random_state=304357).split(q[:DEV]):
        w=z['w'][val]
        assert (w==w[0]).all() and not np.intersect1d(g[fit],g[val]).size
        weights[val]=weight(s[fit]+x[fit]@w[0],inc[fit],p[fit],g[fit])
    weights[DEV:]=weight(s[:DEV]+x[:DEV]@z['w'][DEV],inc[:DEV],p[:DEV],g[:DEV])
    after=base+weights[:,None]*inc
    hit=p==g[:,None]
    ok=hit.any(1)
    def lp(a):return np.where(ok,np.sum(a*hit,1)-logsumexp(a,axis=1),np.nan)
    pred=order(after)
    rotated=base+weights[:,None]*score(src,p,np.r_[np.roll(q[:DEV],1),np.roll(q[DEV:],1)])
    placebo=order(rotated)
    np.savez(OUT/dest,rank=pred,s=after,w=weights,inc=inc)
    times=dict(seconds=time.perf_counter()-t+float(src['seconds']),train=float(src['train']),
        peak=float(src['peak']),prep=float(src['prep']),scope='combined inference and matched comparison')
    for name,i in [('development',slice(0,DEV)),('historical',slice(DEV,None))]:
        a,b=[ranks(h[i],g[i]) for h in (pred,z['rank'])]
        detail=dict(weight=np.unique(weights[i]).tolist(),matched=difference(a,b),
                    control=difference(ranks(placebo[i],g[i]),b),
                    placebo_gain=float(np.nanmean((lp(rotated)-lp(base))[i])),
                    log_gain=float(np.nanmean((lp(after)-lp(base))[i])))
        if name=='development':
            record(key,q[i],pred[i],z['rank'][i],'v371_lexical',cmd,times,
                   'Conditional distribution of entire five-event timelines',name,detail)
        else:
            _,truth,champ,_=champion()
            assert np.array_equal(g[i],truth)
            detail['novel_vs379_and371']={v:int(((a<=10)&(b>10)&(ranks(champ[v],truth)>10)).sum()) for v in VIEWS}
            log(key,dict.fromkeys(VIEWS,pred[i]),cmd,
                'Independent catalog timeline on v371 pool',times,detail)
        print(name,detail,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()
