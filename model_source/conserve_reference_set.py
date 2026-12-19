"""Exploratory v599 after observing v596 errors. No score or outcome thresholds.
Restrict a cold-only treatment to a cold-only exchange. Protect every indexed
item in its original position and abstain when cold set cardinality differs.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from unindexed_test import sources,blocks
from omitted_gate import sort
from v522_benchmark import ROOT,OUT,LOCAL,DEV,N,VIEWS,record,ranks,difference
KEY='v599_preserve_bank'
CMD='python conserve_reference_set.py'

def restrict(a,b,known):
    assert a.shape==b.shape and a.shape[1]==10
    for p in (a,b):
        assert p.min()>=0 and p.max()<len(known)
        assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    overlap=a[:,:,None]==b[:,None,:]
    left=~known[a]&~overlap.any(2)
    right=~known[b]&~overlap.any(1)
    valid=left.sum(1)==right.sum(1)
    y=a.copy()
    y[left&valid[:,None]]=b[right&valid[:,None]]
    assert (np.diff(np.sort(y,axis=1),axis=1)>0).all()
    assert np.array_equal(y[known[a]],a[known[a]])
    assert np.array_equal(known[y],known[a])
    assert np.array_equal(y[~valid],a[~valid])
    assert ((y[valid,:,None]==b[valid,None,:]).any(2)|known[y[valid]]).all()
    return y,dict(abstain_count=int((~valid).sum()),swaps=int((y!=a).sum()))

def development():
    z,base=sources()
    a=sort(z['p'],base)[:,:10]
    b=sort(z['p'],np.load(ROOT/'v594_clock/v595_cross_activity.npz')['score'])[:,:10]
    g=np.load(LOCAL/'layout.npz')['gold'][N:N+DEV]
    details={}
    for v,x,y in zip(VIEWS,np.split(a,2),np.split(b,2)):
        known=np.load(ROOT/f'v310_exchange/dev_{v}.npz')['known']
        pred,info=restrict(x,y,known)
        info['proxy_vs_v553_plus_v559']=difference(ranks(pred,g),ranks(x,g))
        details[v]=info
    return details

def run():
    if (OUT/(KEY+'.json')).exists():return
    a=np.load(OUT/'v586_buyer.npz')
    b=np.load(OUT/'v596_purchase_market.npz')
    w=np.load(LOCAL/'witness.npz')
    dev=development()
    print('proxy dev nets',[dev[v]['proxy_vs_v553_plus_v559']['net'] for v in VIEWS],flush=True)
    start=time.perf_counter()
    pred={};detail={}
    for v in VIEWS:
        pred[v],detail[v]=restrict(a[v],b[v],w[v+'_reference'])
    elapsed=time.perf_counter()-start
    detail.update(development=dev,post_hoc=True,parents=['v586_buyer','v596_purchase_market'])
    record(KEY,pred,CMD,'Post-hoc cold-only exchanges preserving the full reference set',
           dict(seconds=elapsed,scope='projection of cached v596 predictions only'),
           detail,baseline='v586_buyer')
if __name__=='__main__':
    with threadpool_limits(3):run()
