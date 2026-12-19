"""Is the cold exchange using the whole log-odds change?
Compare the previously omitted v435 increment and then a full posterior
difference including calibrated competition. No gold enters decisions.
"""
import time,numpy as np
from threadpoolctl import threadpool_limits
from conditional_frontier import snapshot,intervene
from type_protection import policy,transitions
from wide_consensus import compare
from fusion_benchmark import prior
from choice_fusion import lookup
from omitted_gate import DEST,sort
from v401_benchmark import OUT,LOCAL,ROOT,VIEWS,champion,record,ranks,difference
CMD='python full_shift.py'

def shifts(v):
    z=np.load(OUT/f'v485_joint_market_{v}.npz')
    h=np.load(OUT/f'v486_joint_incumbent_jackknife_{v}.npz')
    x=np.load(OUT/f'v436_bundle_market_{v}.npz')
    b=np.load(DEST/f'pressure_{v}.npz')
    w=np.load(DEST/'market_params.npz')['w']
    p=z['p']
    assert all(np.array_equal(p,file['p']) for file in (h,x,b))
    raw=z['delta']+x['delta']
    np.testing.assert_allclose(h['mean'],raw,atol=1e-5)
    previous=b['score']*w[0]-w[1]-b['price']
    assert np.array_equal(sort(p,previous),np.load(ROOT/'v379_comparisons/v394_competition.npz')[v])
    new=z['s']
    np.testing.assert_allclose((b['score']+raw)*z['w'][0]-z['w'][1]-z['price'],new,atol=1.e-5)
    return p,new,h['folds'],(z['delta'],raw,new-previous)

def run():
    ids,g,a,_=champion()
    ref=np.load(OUT/'v510_padding.npz')
    keys=['v521_complete','v522_odds']
    answers=[{},{}];details=[{},{}]
    t=time.perf_counter()
    for v in VIEWS:
        p,s,folds,steps=shifts(v)
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        f=snapshot(v)
        support=lookup(f['p'],p,s)
        wide,_=compare(a[v],prior(v,ids),p,s,folds,known)
        for i,delta in enumerate(steps):
            cold,d=intervene(f,lookup(f['p'],p,delta),support)
            pred=policy(a[v],cold,wide,known)
            if i==0:
                assert np.array_equal(pred,ref[v])
                continue
            answers[i-1][v]=pred
            stats=dict(cold=d,vs510=difference(ranks(pred,g),ranks(ref[v],g)),
                       transitions=transitions(g,known,a[v],pred))
            details[i-1][v]=stats
            print(v,keys[i-1],d['changed'],stats['vs510'],flush=True)
    for key,r,detail,method in zip(keys,answers,details,['Include the full v435 and v484 evidence on cold challenges',
                   'Change in calibrated log odds including opportunity cost relative to v394']):
        record(key,r,CMD,method,dict(seconds=time.perf_counter()-t,scope='shared two-arm inference'),detail)
if __name__=='__main__':
    with threadpool_limits(2):run()
