"""Does query-independent demand matter after competitive pricing?
Forward-only control shares every review, item embedding and temperature.
"""
import time,json
import numpy as np
from threadpoolctl import threadpool_limits
from background_retrieval import OUT,G,N,DEV,TEMP
from omitted_gate import OUT as LOG,ROOT,DEST,evaluate,bundle_control,extract,sort,ranks,record,champion,VIEWS,difference
from repair_market import estimate,clear
CMD='python background_retrieval.py && python reverse_audit.py'
def transfer(key,devkey,fn,cmd,method):
    info=json.loads((LOG/(devkey+'.json')).read_bytes())
    if (LOG/(key+'.json')).exists() or not info['transfer']:return
    t=time.perf_counter()
    a=bundle_control()
    s=np.load(LOG/(devkey+'.npz'))
    groups=a['p']==np.tile(G[N:N+DEV],2)[:,None]
    w=estimate(s['score'],groups,slice(None))
    pred={};details={}
    _,g,base,_=champion()
    for v in VIEWS:
        z=np.load(LOG/f'v436_bundle_market_{v}.npz')
        p=z['p'];b=np.load(DEST/f'pressure_{v}.npz')
        assert np.array_equal(p,b['p'])
        delta=extract(fn,False,v)@s['beta']
        score=b['score']+z['delta']+delta
        price,total=clear(p,score,w)
        raw=score*w[0]-w[1]-price
        pred[v]=sort(p,raw)
        np.savez(LOG/f'{key}_{v}.npz',p=p,s=raw,delta=delta,price=price,w=w)
        r=ranks(pred[v],g)
        y=ranks(np.load(LOG/'v439_repriced.npz')[v],g)
        details[v]=dict(vs439=difference(r,y),unique=int(((r<=10)&(y>10)&(ranks(base[v],g)>10)).sum()))
    record(key,pred,cmd,method,dict(seconds=time.perf_counter()-t,train=info['rows'][0]['train_seconds'],
                scope='cached fields, calibration and new competitive market'),details)
    print(details,flush=True)
def run():
    _,g,base,_=champion()
    file=np.load(OUT/'both.npz')
    costs=[dict(np.load(OUT/f'channel{k}.npz')) for k in range(2)]
    extra=sum(float(a['seconds']) for a in costs)
    for k,key in enumerate(['v449_forward','v450_reverse']):
        if (LOG/(key+'.json')).exists():continue
        p=file['ratio' if k else 'forward'][DEV:]
        r=ranks(p,g)
        stats={}
        for v in VIEWS:
            prev=ranks(np.load(LOG/'v439_repriced.npz')[v],g)
            b=ranks(base[v],g)
            stats[v]=dict(unique=int(((prev>10)&(b>10)&(r<=10)).sum()),
                        vs_forward=difference(r,ranks(file['forward'][DEV:],g)))
        record(key,dict.fromkeys(VIEWS,p),CMD,'Fit-only reverse demand removed' if k else 'Joint unpriced semantic retrieval',
              dict(seconds=float(file['seconds']),train=extra,scope='CPU normalizer and both retrievals, cached vectors'),stats)
    def fn(p,q,k,v,dev):
        # V435 already includes v428 centroid similarity terms. Add only
        # background *penalties*, centered within each nomination set.
        x=np.stack([-z['norm'][p] for z in costs],2)
        return x-x.mean(1,keepdims=True)
    key='v451_background'
    z=evaluate(key,fn,CMD,'Per-item reverse demand conditional on all v435 evidence',train=extra,bundle=True)
    if z['transfer']:transfer('v452_background_market',key,fn,CMD,'Repriced reverse demand on the frozen v435 panel')
if __name__=='__main__':
    with threadpool_limits(3):run()
