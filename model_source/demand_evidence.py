"""Condition the new semantic nominations on per-product exposure.
One joint contrast, fixed units, estimated as incremental evidence over v435.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from background_retrieval import OUT,N,TEMP
from omitted_gate import evaluate
from reverse_audit import transfer
CMD='python background_retrieval.py && python demand_evidence.py'
class Contrast:
    def __init__(self):
        self.costs=[dict(np.load(OUT/f'channel{k}.npz')) for k in range(2)]
    def __call__(self,p,q,k,v,dev):
        path=OUT/f'contrast_{v}_{dev}.npz'
        if not path.exists():
            xx=[]
            for a,t in zip(self.costs,TEMP):
                values=np.vstack([np.einsum('ij,ikj->ik',a['q'][q[sl]-N],a['docs'][p[sl]])
                                    for sl in (slice(i,i+48) for i in range(0,len(p),48))])/t
                x=values-a['norm'][p]
                xx.append(x-x.mean(1,keepdims=True))
            # The weaker channel must concur to raise this additional lower bound.
            # No inferred category or product is a target at inference.
            np.savez(path,p=p,q=q,x=np.stack([*xx,np.minimum(*xx)],2))
        z=np.load(path)
        assert np.array_equal(z['p'],p) and np.array_equal(z['q'],q)
        return z['x']
def run():
    model=Contrast()
    key='v453_likelihood'
    z=evaluate(key,model,CMD,'Joint semantic likelihood ratios with lower envelope',bundle=True,
               train=sum(float(a['seconds']) for a in model.costs),extra=dict(temperature=list(TEMP)))
    if z['transfer']:transfer('v454_likelihood_market',key,model,CMD,'Reprice conditional semantic log ratios')
if __name__=='__main__':
    with threadpool_limits(3):run()
