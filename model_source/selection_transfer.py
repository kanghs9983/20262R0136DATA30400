"""Join independent retrieval evidence and a context-free sampling prior.
Every new coefficient is estimated on the same disjoint development groups.
The two historical comparators remain unchanged, including top-five protection.
"""
import numpy as np,time,json
from threadpoolctl import threadpool_limits
from population_prior import OUT as POP
from omitted_gate import OUT,ROOT,LOCAL,champion,record,ranks,difference,VIEWS,evaluate
from choice_fusion import lookup
from conditional_frontier import snapshot,intervene
from type_protection import policy,transitions
from fusion_benchmark import prior
from wide_consensus import compare,conditional,Bundle,Contrast
from reverse_audit import transfer
CMD='python population_structure.py && python demand_evidence.py && python selection_transfer.py'

class Joint:
    def __init__(self,semantic):
        self.prior=np.load(POP/'structural.npz')['signals']
        self.semantic=semantic
    def __call__(self,p,q,k,v,dev):
        x=self.semantic(p,q,k,v,dev)
        return np.concatenate([x,self.prior[p]*(~k[:,:,None])],2)
def combined(key,mname,dname,fn,command):
    if (OUT/(key+'.json')).exists():return
    t=time.perf_counter()
    ids,g,a,_=champion()
    rank={};details={}
    models=[('v435_bundle',Bundle()),(dname,fn)]
    for v in VIEWS:
        p,mean,folds=conditional(v,key,models)
        b=np.load(OUT/f'v436_bundle_market_{v}.npz')
        z=np.load(OUT/f'{mname}_{v}.npz')
        assert np.array_equal(p,b['p']) and np.array_equal(p,z['p'])
        np.testing.assert_allclose(mean,z['delta']+b['delta'],atol=1.e-5)
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        f=snapshot(v)
        cold,_=intervene(f,lookup(f['p'],p,z['delta']),lookup(f['p'],p,z['s']))
        wide,_=compare(a[v],prior(v,ids),p,z['s'],folds,known)
        rank[v]=policy(a[v],cold,wide,known)
        prev=np.load(OUT/'v474_incumbent.npz')[v]
        details[v]=dict(vs474=difference(ranks(rank[v],g),ranks(prev,g)),
                       transition=transitions(g,known,a[v],rank[v]))
    record(key,rank,command,'Candidate selection and semantic evidence under the two frozen incumbent rules',
           dict(seconds=time.perf_counter()-t,scope='frozen voters, conditional pressure, selection'),details)
    print('vs474',[(v,h['vs474']) for v,h in details.items()],flush=True)

def trial(keys,model,cmd,deps):
    info=[json.loads((OUT/(k+'.json')).read_bytes()) for k in deps]
    if not all(x['transfer'] for x in info):return
    d,m,k=keys
    res=evaluate(d,model,cmd,'Conditional joint calibration of sampling likelihood and semantic evidence',
              train=sum(x['rows'][0]['train_seconds'] for x in info),bundle=True,extra=dict(inputs=deps))
    if res['transfer']:
        transfer(m,d,model,cmd,'Sampling and semantic inference on all 300 natural nominations')
        combined(k,m,d,model,cmd)
if __name__=='__main__':
    with threadpool_limits(3):
        trial(('v484_joint','v485_joint_market','v486_joint_incumbent'),Joint(Contrast()),CMD,
              ['v453_likelihood','v482_structure'])
