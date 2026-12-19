"""Remove common relevance before composing new sources with a strong anchor.
Each slate supplies a weighted nuisance regression. It has no access to
the correct item. A zero increment is the neutral prediction off the slate.
"""
import numpy as np,json
from scipy.special import softmax
from omitted_gate import OUT,EX,ROOT,VIEWS,DEV,evaluate,historical,threadpool_limits
from two_sided import readings
from kernel_audit import Direction
CMD='python two_sided.py && python kernel_audit.py && python evidence_innovation.py'

def novel(p,q,k,v,dev):
    base=np.load(EX/('panel_'+('dev_' if dev else 'held_')+v+'.npz'))
    assert np.array_equal(p,base['pool'])
    f=base['x']
    # Identical catalog columns on both populations, separate from reference features.
    c=f[:,:,1:5]+f[:,:,5:9]
    b=f[:,:,9:13]+f[:,:,13:17]
    neutral=np.dstack([c,b]).astype('d')
    z=readings(p,q,k,v,dev)
    h=Direction([2])(p,q,k,v,dev)
    y=np.dstack([z,h]).astype('d')
    w=softmax(.25*(c[:,:,0]+b[:,:,0]),1).astype('d')
    def residual(src):
        return src-(w[:,:,None]*src).sum(1,keepdims=True)
    x=residual(neutral);y=residual(y)
    wx=(w[:,:,None]*x).transpose(0,2,1)
    a=np.linalg.solve(wx@x+.025*np.eye(x.shape[2]),wx@y)
    innov=y-x@a
    return innov.astype('f')

def run():
    keys=['v408_alignment','v412_context','v416_partial']
    old=[json.loads((OUT/(k+'.json')).read_bytes()) for k in keys]
    assert all(r['transfer'] for r in old)
    key='v422_innovation'
    z=evaluate(key,novel,CMD,'Per-slate residualization of three new models against shared relevance',
            train=sum(r['rows'][0]['train_seconds'] for r in old),peak=max(r['rows'][0]['gpu_peak_mib'] for r in old))
    if z['transfer']:
        historical('v423_innovation_market',novel,key,CMD,'Orthogonal evidence followed by repricing')
        from alignment_replay import transfer
        from choice_fusion import lookup
        def fetch(p,v):
            a=np.load(OUT/f'v423_innovation_market_{v}.npz')
            return lookup(p,a['p'],a['delta'],fill=0.)
        transfer('v424_innovation_inside',fetch,'Independent evidence after projecting out shared relevance',CMD,z['rows'][0])
if __name__=='__main__':
    with threadpool_limits(3):run()
