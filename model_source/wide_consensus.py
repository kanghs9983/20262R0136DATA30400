"""Open the legacy candidate boundary without training on the legacy ranker.
Measure a counterfactual change in evidence, with a soft disagreement cost.
The two archive probabilities can veto a move but are never fit targets.
"""
import time,json,numpy as np
from threadpoolctl import threadpool_limits
from omitted_gate import OUT,DEST,extract,champion,VIEWS,record,LOCAL,ranks,difference
from context_mixture import Bundle
from demand_evidence import Contrast
from choice_fusion import lookup
from fusion_benchmark import prior
CMD='python demand_evidence.py && python wide_consensus.py'
def conditional(v,key,models):
    """Change in log support under five delete-group fits of the new evidence.
    Earlier relevance, price and exposure parameters stay fixed on both sides.
    """
    file=OUT/f'{key}_jackknife_{v}.npz'
    raw=np.load(DEST/f'pressure_{v}.npz')
    p=raw['p']
    if not file.exists():
        mean=np.zeros_like(raw['score'],dtype='d')
        folds=np.zeros((5,*p.shape),'f')
        for name,fn in models:
            c=np.load(OUT/(name+'.npz'))
            x=extract(fn,False,v)
            mean+=x@c['beta']
            for j,w in enumerate(c['folds']):folds[j]+=x@w
        np.savez(file,p=p,mean=mean,folds=folds)
    z=np.load(file)
    assert np.array_equal(z['p'],p)
    return p,z['mean'],z['folds']

def exchange_values(anchor,heads,p,posterior,shift):
    def diff(x):return x[:,:,None]-lookup(anchor[:,5:],p,x)[:,None,:]
    # A common shift cannot create a preference. Margins are formed inside
    # each query, only on actually measured pairs including old incumbents.
    inside=(p[:,:,None]==anchor[:,None,:]).any(2)
    better=diff(posterior)
    possible=(~inside)[:,:,None]&(better>0)
    bound=np.minimum.reduce([diff(h) for h in shift])
    # Positive old disagreements imply a minimum cost; the current top ten
    # define the revealed weak preference where the original heads differ.
    cost=np.zeros_like(better)
    for head in heads[1:]:
        y=lookup(p,heads[0],head)
        cost=np.maximum(cost,-diff(np.log(np.where(y>0,y,np.nan))))
    free=np.where(possible,np.minimum(better,bound)-cost,-np.inf)
    valid=(free>0)&np.isfinite(free)
    # Compare the posterior risk differences, discount by the worst plausible
    # odds. True status, known flag and diagnostics never enter this selection.
    u=np.exp(posterior-posterior.max(1,keepdims=True))
    value=u[:,:,None]*(-np.expm1(-np.where(valid,free,0.)))
    return value

def best_exchange(anchor,p,value):
    i=np.flatnonzero((value>0).any((1,2)))
    j,k=np.divmod(value.reshape(len(anchor),-1).argmax(1)[i],5)
    out=anchor.copy()
    out[i,5+k]=p[i,j]
    assert np.array_equal(anchor[:,:5],out[:,:5]) and ((out!=anchor).sum(1)<=1).all()
    return out,i,j,k

def compare(anchor,heads,p,posterior,shift,known):
    value=exchange_values(anchor,heads,p,posterior,shift)
    out,i,j,k=best_exchange(anchor,p,value)
    report=dict(changed=len(i),incoming_reference=int(known[p[i,j]].sum()),
                cross_status=int((known[p[i,j]]!=known[anchor[i,5+k]]).sum()),
                outside53=None)
    return out,report

def run():
    key='v473_wide'
    if (OUT/(key+'.json')).exists():return
    start=time.perf_counter();ids,_,a,_=champion()
    pred={};details={}
    models=[('v435_bundle',Bundle()),('v453_likelihood',Contrast())]
    for v in VIEWS:
        p,mean,folds=conditional(v,key,models)
        r=np.load(OUT/f'v454_likelihood_market_{v}.npz')
        b=np.load(OUT/f'v436_bundle_market_{v}.npz')
        assert np.array_equal(p,r['p']) and np.array_equal(p,b['p'])
        np.testing.assert_allclose(mean,r['delta']+b['delta'],atol=1.e-5)
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        pred[v],details[v]=compare(a[v],prior(v,ids),p,r['s'],folds,known)
        orig=np.load(OUT/f'frontier_{v}.npz')['p']
        changed=pred[v]!=a[v]
        present=(pred[v][:,:,None]==orig[:,None,:]).any(2)
        details[v]['outside53']=int((changed&~present).sum())
    record(key,pred,CMD,'All 300 items, worst incremental odds across five grouped calibration fits',
           dict(seconds=time.perf_counter()-start,scope='cached semantic inputs and fixed posterior'),details)
    print(details,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()
