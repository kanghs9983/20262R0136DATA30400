"""Check robustness under a different retrieval channel before changing a v241 decision.
Retrospective replay only. Fit-free. No test rows or saved slates.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from cold_uncertainty import safe
from conditional_replay import replay
from audit_dual import sources,mix,check
from audit_paired_views import panels,VIEWS,ROOT,DEST,DEV,difference,ranks_of,report

CMD='python audit_stable_core.py'

def retain(x,y,other):
    # For each query, require robust consensus on both ends of a membership change.
    added=~(y[:,:,None]==x[:,None,:]).any(2)
    removed=~(x[:,:,None]==y[:,None,:]).any(2)
    opposed=(added&~(y[:,:,None]==other[:,None,:]).any(2)).any(1)
    opposed|=(removed&(x[:,:,None]==other[:,None,:]).any(2)).any(1)
    return np.where(opposed[:,None],x,y),int(opposed.sum())

def cold():
    ids,_,base=panels()
    prior=dict(np.load(ROOT/'v251_conditional_blocks/replay.npz'))
    signal=np.load(ROOT/'v251_conditional_blocks/neural.npz')
    split=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    dense=np.load(DEST/'vectors4.npz')['rank'][DEV:]
    assert np.array_equal(ids,split['qids'])
    stable={};info={}
    for v in VIEWS:
        c=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
        assert np.array_equal(c['qids'],ids)
        y=base[v].copy()
        for k in range(4):
            z=split['fold']==k
            pc={name:arr[z] for name,arr in c.items()}
            w=np.load(ROOT/f'v241_cold_uncertainty/fold{k}.npz')
            args=[w[name] for name in ('mu','sd','beta','cov')]
            assert np.array_equal(safe(pc,args),base[v][z])
            assert np.array_equal(replay(pc,args,signal[v][z]),prior[v][z])
            # Paired counterfactual holding every other route and residual fixed.
            eq=pc['items'][:,:,None]==dense[z,None,:]
            has=eq.any(2)
            pc['x'][:,:,13]=-np.log1p(np.where(has,eq.argmax(2),300))
            pc['x'][:,:,14]=has
            y[z]=replay(pc,args,signal[v][z])
        stable[v],blocked=retain(base[v],prior[v],y)
        info[v]=dict(blocked=blocked)
    return stable,info,prior

def checked(stable,a,c,d):
    paired,extra=mix(stable,a,d,a)
    for v in VIEWS:
        # Do not remove an item if the new independent catalog orders the two
        # measured products in the opposite order. Missing comparisons abstain.
        before,after=stable[v],paired[v]
        i,j=np.where(before!=after)
        rank=c[v][i]
        match1=rank==before[i,j,None]
        match2=rank==after[i,j,None]
        veto=match1.any(1)&match2.any(1)&(match1.argmax(1)<match2.argmax(1))
        after[i[veto],j[veto]]=before[i[veto],j[veto]]
        extra[v]['reference_vetoes']=int(veto.sum())
        assert np.array_equal(after[:,:5],stable[v][:,:5])
    return paired,extra

def audit():
    t=time.perf_counter()
    stable,info,prior=cold()
    sec=time.perf_counter()-t
    _,g,anchor=panels()
    a,b,c,d=sources()
    z,_=mix(prior,a,d,a)
    check(z,g,anchor,[(30,11),(25,9)])
    for v in VIEWS:
        info[v]['vs_v241']=difference(ranks_of(stable[v],g),ranks_of(anchor[v],g))
    report('v278_core',stable,prior,CMD,'offline archived cold stability vs v251',
           dict(seconds=sec,scope='cold including archive identity checks'),info)
    t=time.perf_counter()
    paired,extra=checked(stable,a,c,d)
    for v in VIEWS:
        extra[v]['vs_v241']=difference(ranks_of(paired[v],g),ranks_of(anchor[v],g))
    report('v278_checked',paired,z,CMD,'offline cold stability and independent veto vs v276_reference',
           dict(seconds=sec+time.perf_counter()-t,scope='cold + routing including archive identity checks'),extra)

if __name__=='__main__':
    with threadpool_limits(2):
        audit()
