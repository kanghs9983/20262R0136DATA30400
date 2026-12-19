"""Re-estimate out-of-panel probability and score temperature after changing
the score distribution. Development only. The earlier market retains its own
parameters. Compare against that market before changing any old prediction.
"""
import time,json,numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from omitted_gate import ROOT,LOCAL,OUT,DEV,N,G,control,sort,ranks,difference,record,VIEWS,champion
from consent_fusion import DEST
from outside_pressure import clear
from fusion_benchmark import prior
from paired_reserve import prepare
from verify_v401 import apply
CMD='python context_mixture.py && python repair_market.py'
OLD=ROOT/'v379_comparisons'

def estimate(s,y,train):
    a=s[train].astype('d');b=y[train]
    yy=np.column_stack([b,~b.any(1)])
    def objective(w):
        logits=np.column_stack([a*w[0],np.full(len(a),w[1])])
        d=softmax(logits,1)-yy
        grad=np.array([(a*d[:,:-1]).sum(),d[:,-1].sum()])+w
        return logsumexp(logits,1).sum()-logits[yy].sum()+.5*w@w,grad
    opt=minimize(objective,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.1,3.),(-20.,20.)])
    assert opt.success
    return opt.x

def parameters():
    path=OUT/'calibration.npz'
    if path.exists():return np.load(path)
    t=time.perf_counter()
    a=control();fold=a['fold'];p=a['p']
    y=p==np.tile(G[N:N+DEV],2)[:,None]
    z=np.load(OUT/'v435_bundle.npz')
    s=z['score'].astype('d')
    assert np.array_equal(sort(p,s),z['rank'])
    prev=np.load(DEST/'market_params.npz')['w']
    np.testing.assert_allclose(prev,estimate(a['old'],y,slice(None)),atol=2.e-5)
    # The initial fit uses the saved OOF scores. Group-calibration diagnostics
    # are cross-fitted at the second stage, not an untouched nested holdout.
    w=estimate(s,y,slice(None));held=np.zeros_like(s);params=[]
    for j in range(5):
        ev=fold==j
        assert np.array_equal(ev[:DEV],ev[DEV:])
        h=estimate(s,y,~ev);params.append(h)
        held[ev]=s[ev]*h[0]-h[1]
    expected=[];loss=[]
    for u in [s*prev[0]-prev[1],held,s*w[0]-w[1]]:
        ell=np.logaddexp(0.,logsumexp(u,1))
        expected.append(float(np.exp(-ell).sum()))
        loss.append(float(np.mean(ell-(u*y).sum(1))))
    print('outside mass',round(expected[0],2),'->',round(expected[1],2),'observed',int((~y.any(1)).sum()),
        'cross entropy',np.round(loss,5),flush=True)
    np.savez(path,prev=prev,w=w,folds=params,expected=expected,loss=loss,actual=int((~y.any(1)).sum()),seconds=time.perf_counter()-t)
    return np.load(path)

def market(v,z):
    dst=OUT/f'repriced_{v}.npz'
    if not dst.exists():
        u=np.load(OUT/f'v436_bundle_market_{v}.npz')
        old=np.load(DEST/f'pressure_{v}.npz')
        p=u['p'];w=z['w']
        assert np.array_equal(p,old['p'])
        raw=old['score']+u['delta']
        np.testing.assert_allclose(raw*z['prev'][0]-z['prev'][1]-u['price'],u['s'],atol=1.e-8)
        price,totals=clear(p,raw,w)
        s=raw*w[0]-w[1]-price
        # Adapter keeps the original reserve function and parameter file frozen.
        score=(s+price+z['prev'][1])/z['prev'][0]
        assert np.isfinite(score).all()
        np.savez(dst,p=p,s=s,score=score,price=price,totals=totals)
    return dict(np.load(dst))

def run():
    z=parameters()
    if z['loss'][1]>=z['loss'][0]:return
    ids,g,champ,_=champion()
    t=time.perf_counter()
    experts=prepare()
    cold=np.load(OLD/'v399_tempered.npz')
    timing=json.loads((OUT/'v435_bundle.json').read_bytes())['rows'][0]
    for key,desc in [('v439_repriced','Out-of-panel calibration restored before market'),
                    ('v440_repriced_warm','Use recalibrated odds at v401 reference admission')]:
        if (OUT/(key+'.json')).exists():continue
        pred={};detail={}
        for v in VIEWS:
            m=market(v,z)
            if key=='v439_repriced':
                pred[v]=sort(m['p'],m['s'])
                before=np.load(OUT/'v436_bundle_market.npz')[v]
                detail[v]=dict(vs436=difference(ranks(pred[v],g),ranks(before,g)),
                      outside_sums=z['expected'].tolist(),loss=z['loss'].tolist())
            else:
                heads=prior(v,ids)
                assert np.array_equal(apply(cold[v],v,heads,experts)[1],champ[v])
                _,pred[v]=apply(cold[v],v,heads,experts,market=m)
                detail[v]=dict(changed=int((pred[v]!=champ[v]).any(1).sum()))
        record(key,pred,CMD,desc,dict(seconds=time.perf_counter()-t,scope='cached v435 and incremental pricing',
                  train=float(z['seconds'])+timing['train_seconds'],peak=timing['gpu_peak_mib']),detail)
        print(key,detail,flush=True);t=time.perf_counter()
if __name__=='__main__':
    with threadpool_limits(3):run()
