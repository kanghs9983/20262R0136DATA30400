"""v300. Hold the expanded validation bank fixed and train on catalog distractors too."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from fusion_benchmark import DIR,FRAG,LOCAL,VIEWS,log,baseline,prior,ranks
from audit_abstention import route
from paired_market import market
from orthogonal_fusion import components,join,stable_core
from audit_set_expert import complement

CMD='python audit_matched_bank.py'
def train():
    from reference_supplement import prepare
    from memory_edges import build
    from memory_abstain import run
    if not (DIR/'matched/neural_bank.npz').exists():
        prepare(True)
        build(extra='fit')
        run(True)

def evaluate():
    a=baseline()
    g=a['gold']
    outside=np.load(DIR/'outside.npz')
    nn=np.load(DIR/'matched/neural_bank.npz')
    stats={}
    for v in VIEWS:
        new=ranks(nn[v],g)<=10
        old=ranks(outside[v+'_edge'],g)<=10
        stats[v]=dict(new=int((new&~old).sum()),lost=int((old&~new).sum()),
                      unique_vs_v278=int((new&(ranks(a[v],g)>10)).sum()))
    print(stats)
    log('v300_bank',nn,CMD,'expanded train and evaluation reference bank',
        {k:float(nn[k]) for k in ('train','seconds','peak')},stats)
    a,original,p,delta=components()
    cold=stable_core(a,p,delta)
    t=time.perf_counter()
    cat=np.load(FRAG/'dual.npz')
    tree={v+s:outside[v+'_tree'+s] for v in VIEWS for s in ('','_score')}
    warm={}
    for v in VIEWS:
        args=(a[v],np.load(LOCAL/'witness.npz')[v+'_reference'],prior(v,a['qids']),cat[v],cat[v+'_score'])
        admit,_=route(*args,tree,nn,v,admit_only=True)
        fallback=market(*args,tree[v],tree[v+'_score'],True)
        warm[v]=np.where((admit==a[v]).all(1)[:,None],fallback,admit)
    mixed=join(a,warm,cold)
    log('v300_matched',mixed,CMD,'same two-stage admission as v299, new hard negatives in neural branch',
        dict(seconds=time.perf_counter()-t,scope='warm policy only'))
    previous=complement(a,original)
    preserved={v:np.where((previous[v]==a[v]).all(1)[:,None],warm[v],previous[v]) for v in VIEWS}
    log('v300_preserve',join(a,preserved,cold),CMD,'same v294 abstentions-only policy as v299_preserve',
        dict(seconds=time.perf_counter()-t,scope='both warm policies only'))
    return mixed

if __name__=='__main__':
    with threadpool_limits(3):
        train()
        evaluate()
