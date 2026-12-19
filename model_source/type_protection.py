"""Exploratory follow-up motivated by v473 outcomes, not a fresh holdout.
Protect unindexed incumbents with the old uncertainty test. Reference-backed
incumbents are outside that model's scope. Neither view uses the other's data.
"""
import time,json
import numpy as np
from v401_benchmark import ROOT,LOCAL,OUT,VIEWS,record,champion,ranks,difference
CMD='python conditional_frontier.py && python wide_consensus.py && python type_protection.py'
def policy(base,cold,wide,known):
    one=wide!=base;two=cold!=base
    assert (one.sum(1)<=1).all() and (two.sum(1)<=1).all()
    assert not known[base[two]].any() and not known[cold[two]].any()
    # Do not permit a generic test to overturn any cold expert decision.
    # All decisions depend on the visible incumbent, never the target status.
    eligible=one&known[base]
    idx=np.any(eligible,1)&~np.any(two,1)
    return np.where(idx[:,None],wide,cold)
def transitions(g,k,base,out):
    i,j=np.where(base!=out)
    a,b=base[i,j],out[i,j]
    flag=2*k[a]+k[b]
    def counts(v):return np.bincount(flag[v],minlength=4).tolist()
    return dict(order=['cold-cold','cold-reference','reference-cold','reference-reference'],
            changes=counts(slice(None)),new=counts(b==g[i]),lost=counts(a==g[i]))
def run():
    key='v474_incumbent'
    if (OUT/(key+'.json')).exists():return
    t=time.perf_counter()
    _,g,base,_=champion()
    pred={};extra={}
    for v in VIEWS:
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        c=np.load(OUT/'v460_frontier.npz')[v]
        a=np.load(OUT/'v473_wide.npz')[v]
        pred[v]=policy(base[v],c,a,k)
        extra[v]=dict(before=transitions(g,k,base[v],a),after=transitions(g,k,base[v],pred[v]))
    record(key,pred,CMD,'Exploratory separate protection by incumbent reference availability',
           dict(seconds=time.perf_counter()-t,scope='policy only on cached inputs'),extra)
if __name__=='__main__':run()
