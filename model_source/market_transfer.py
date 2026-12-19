"""v322. Transport the repeat test to the archived comparison only.
No old predictions, scores, or labels are used for the market estimator.
"""
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
from exchange_benchmark import OUT,VIEWS,current,log,LOCAL,N,DEV
from fusion_benchmark import prior
from cohort_search import OUT as BENCH
from repeat_buyers import infer
from availability_auction import exchange
from audit_slate import carry
from choice_fusion import lookup

def replay(base,v,heads,p,s,price,extra=None):
    y=exchange(base[v],heads,p,s,price)[0]
    changed=(y!=base[v]).any(1)
    if extra is None:
        cold=carry(base,p,-price)[v]
    else:cold=extra
    return np.where(changed[:,None],y,cold)

def instrument():
    z=np.load(BENCH/'market4.npz')
    head=np.load(BENCH/'choice4.npz')
    assert np.array_equal(z['take'],np.arange(N,N+4800))
    p,s,v=z['p0'][DEV:],head['s0'][DEV:],z['vec'][DEV:,0]
    cache=BENCH/'allocation.npz'
    if not cache.exists():
        t=time.perf_counter()
        a,meta=infer(p,s,v,4,full=True)
        np.savez(cache,price=a,meta=json.dumps(meta),seconds=time.perf_counter()-t)
    info=np.load(cache)
    return p,s,info['price'],json.loads(str(info['meta']))

def run():
    t=time.perf_counter()
    ids,g,b=current()
    assert np.array_equal(ids,np.load(LOCAL/'layout.npz')['qids'][N+DEV:])
    old=np.load(OUT/'v316_replay.npz')
    p,s,c,info=instrument()
    print('unlabelled repeat check',info,flush=True)
    before=np.take_along_axis(p,np.argsort(-s,1,kind='stable'),1)
    after=np.take_along_axis(p,np.argsort(c-s,1,kind='stable'),1)
    a,h=[(r[:,:10]==g[:,None]).any(1) for r in (before,after)]
    info['catalog_vs_unpriced']=dict(new=int((h&~a).sum()),lost=int((a&~h).sum()))
    log('v322_catalog',dict.fromkeys(VIEWS,after),'python market_transfer.py',
        'Independent catalog market without reference history. Same ranking for both views.',
        dict(seconds=time.perf_counter()-t,scope='cached search and training excluded'),info,True)
    result={}
    t=time.perf_counter()
    for v in VIEWS:
        src=np.load(OUT/f'panel_held_{v}.npz')['pool']
        utility=np.load(OUT/f'utility_{v}.npz')['held']
        price=np.load(OUT/f'cavity_{v}.npz')['price']
        if info['repeat_hat']>0:
            # Transfer only cohort prevalence. Do not assume the two banks have
            # the same pairwise agreement or pool coverage as the catalog model.
            price=price*(1.-info['repeat_hat'])
        y=replay({**b,'qids':ids},v,prior(v,ids),src,utility,price)
        if info['repeat_hat']==0:np.testing.assert_array_equal(y,old[v])
        result[v]=y
    log('v322_repeat',result,'python market_transfer.py',
        'v316 with cohort-dependent competition attenuation from independent catalog pairs',
        dict(seconds=time.perf_counter()-t,scope='cached market instrument'),info)

if __name__=='__main__':
    with threadpool_limits(3):run()
