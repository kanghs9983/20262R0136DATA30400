"""Arbitrate only previously disputed slots with a new verifier.

All three proposers predate the verifier. Freeze their assignments and
ask whether a verifier trained on different products endorses a change.
No score is imputed on missing reference pairs. Archive agreement alone
cannot undo an accepted cold or reading-based improvement.
"""
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,LOCAL,ROOT,VIEWS,champion,record,ranks,difference
from choice_fusion import lookup
from type_protection import transitions
from projected_slate import match
from slate_likelihood import lookup as sorted_lookup
from joint_ballot import support
CMD='python verify_identity_gain.py && python reference_referee.py'
T=ROOT/'v558_identity'

def referee(anchor,base,same,cross,k,bayes,p,score):
    # Only the original proposer may authorize a given trade. Score both
    # the displaced and the proposed product on the same evidence scale.
    offers=np.column_stack([same[:,5:],cross[:,5:]])
    valid_anchor=(base[:,5:]==anchor[:,5:])
    dup=np.tril(offers[:,:,None]==offers[:,None,:],-1)
    first=np.argmax(offers[:,:,None]==offers[:,None,:],axis=2)
    mapped=np.arange(10)[None,:]==first
    assert np.array_equal(mapped,~dup.any(2))
    source=np.tile(np.arange(5),2)
    assigned=np.arange(5)[None,:,None]==source[None,None,:]
    available=~(base[:,:,None]==offers[:,None,:]).any(1)
    same_item=offers[:,None,:]==offers[:,:,None]
    license=(assigned.astype('i')@same_item.astype('i'))>0
    valid=valid_anchor[:,:,None]&available[:,None,:]&license&mapped[:,None,:]
    old=base[:,5:]
    def evaluate(items):
        prior=sorted_lookup(items,bayes['u'],bayes['z'])
        adj=lookup(items,p,score)
        # Reference absence is distinct from a missing measured reference.
        return prior,np.where(k[items],adj,0.)
    before,x=evaluate(old);after,y=evaluate(offers)
    change=y[:,None,:]-x[:,:,None]
    delta=after[:,None,:]-before[:,:,None]
    ok=valid&np.isfinite(change)&(change>0)&(delta>0)&(before[:,:,None]>0)
    utility=np.where(ok,delta*(-np.expm1(-np.where(ok,change,0.))),0.)
    out=match(base,offers,utility)
    assert np.array_equal(out[base!=anchor],base[base!=anchor])
    return out,dict(disputed=int(valid.any((1,2)).sum()),verified=int(ok.any((1,2)).sum()))

def run():
    key='v561_referee'
    if (OUT/(key+'.json')).exists():return
    z=json.loads((OUT/'v559_identity.json').read_bytes())['details']
    assert z['transfer']
    scale,bias=z['beta']
    ids,g,a,_=champion()
    pred={};detail={};t=time.perf_counter()
    for i,v in enumerate(VIEWS):
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        b,c,d=[np.load(OUT/(q+'.npz'))[v] for q in ('v555_ballot','v556_allocation','v557_reciprocal')]
        f=support(v,ids,i)
        scores=np.load(T/f'held_{v}.npz')
        pred[v],info=referee(a[v],b,c,d,k,f,scores['p'],scores['logits'][:,:,1]*scale+bias)
        detail[v]=dict(**info,vs555=difference(ranks(pred[v],g),ranks(b,g)),
                       trades=transitions(g,k,b,pred[v]))
    record(key,pred,CMD,'Conditional verifier adjudicates disputed reference positions under prior and measurement agreement',
           dict(seconds=time.perf_counter()-t,scope='cached evidence, constrained decision only'),detail)
    print(detail,flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()
