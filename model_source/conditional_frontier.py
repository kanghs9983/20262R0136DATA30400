"""Single-slot interventions on the deployed lower confidence margins.

Construct four conservative comparisons using the two historical retrieval
variants and two contextual widths. Keep the clock and store history. No
learning from the archived scores, or any access to historical truth during
the intervention. A positive challenger must reverse an existing decision.
"""
import numpy as np,time
from threadpoolctl import threadpool_limits
from v401_benchmark import champion,ROOT,OUT,VIEWS,record
from robust_trade import compare,apply,OUT as TRACE
from verify_v401 import params
from conditional_era import clocks
from choice_fusion import lookup
from local_postings import N,DEV
from template_calendar import OUT as CLOCK
CMD='python demand_evidence.py && python conditional_frontier.py'
def snapshot(v):
    f=OUT/f'frontier_{v}.npz'
    if not f.exists():
        c=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
        tr=dict(np.load(TRACE/f'{v}.npz'))
        p=c['items']
        a,b=clocks(p,N+DEV+np.arange(len(p)))
        sl=slice(0,53) if v=='main' else slice(53,106)
        stores=np.load(TRACE/'complete.npz')['inc'][:,sl]
        wt=np.load(TRACE/'conditional.npz')['theta']
        d,t,bias=params()
        q=np.load(CLOCK/'density.npz')['query'][N+DEV:]
        tr['inc']=a*wt[0]+b*wt[1]+stores*wt[2]+np.einsum('ijk,ik->ij',d[p],q)*t-bias[p]
        anchor=np.load(ROOT/'v379_comparisons/v401_overlap.npz')[v]
        eq=anchor[:,5:,None]==p[:,None,:]
        i=eq.argmax(2)
        valid=tr['measured']&~c['known']&c['valid']
        valid[:,:5]&=~c['protect']
        drop=eq.any(2)&np.take_along_axis(valid,i,1)
        put=valid&~(p[:,:,None]==anchor[:,None,:]).any(2)
        ok=drop[:,:,None]&put[:,None,:]
        low,high=compare(tr,i,ok)
        assert np.isfinite(low[ok]).all() and np.isfinite(high[ok]).all()
        np.savez(f,anchor=anchor,p=p,low=low,high=high,i=i,ok=ok,qids=c['qids'])
    return dict(np.load(f))
def gap(a,i):
    return a[:,None,:]-np.take_along_axis(a,i,1)[:,:,None]

def intervene(z,values,support):
    inc=gap(values,z['i'])
    allowed=z['ok']&(z['low']<=0)&(gap(support,z['i'])>0)&np.isfinite(inc)
    # The new model must *cause* the sign flip. A rule change alone cannot.
    changed=np.where(allowed,z['low']+inc,-np.inf)
    y=apply(z['p'],z['anchor'],changed)
    assert ((y!=z['anchor']).sum(1)<=1).all()
    return y,dict(eligible=int(allowed.any((1,2)).sum()),changed=int((y!=z['anchor']).any(1).sum()))
def run():
    key='v460_frontier'
    if (OUT/(key+'.json')).exists():return
    t=time.perf_counter()
    ids,_,base,_=champion()
    pred={};details={}
    for v in VIEWS:
        z=snapshot(v)
        assert np.array_equal(base[v],z['anchor']) and np.array_equal(ids,z['qids'])
        model=np.load(OUT/f'v454_likelihood_market_{v}.npz')
        inc,s=[lookup(z['p'],model['p'],model[name]) for name in ('delta','s')]
        pred[v],details[v]=intervene(z,inc,s)
    record(key,pred,CMD,'Conditional density reversals under four frozen uncertainty comparisons',
           dict(seconds=time.perf_counter()-t,scope='cached upper and lower margin construction and selection'),details)
    print(details,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()
