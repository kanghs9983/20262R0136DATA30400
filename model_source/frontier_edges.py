"""Recover buyer identity along the extended frontier, including all
buyers of every new competitor. No labels are read to select edges."""
import sys,time
import numpy as np
from graph_inputs import extract,key,origin,CAT,FILE
from deep_inputs import ADDED,CACHE,EXTRA,evidence
from frontier_market import INDEX,ROOT,F,sha,save,commit,threadpool_limits,design,source

EDGE=ROOT/'physical_edges.npz'
def inputs():return [sha(p) for p in (INDEX,CAT,FILE,EXTRA,ADDED,CACHE)]+list(origin())
def run(verify):
    start=time.perf_counter()
    src=inputs()
    g,_,tr,b,h=design()
    a=np.load(INDEX)
    assert a['source'].tolist()==source() and np.array_equal(a['q'],tr)
    assert np.load(CACHE)['proof'].tolist()==evidence()
    target=key(tr,a['p'])[a['ok']]
    assert np.unique(target).size==len(target)
    old=[np.load(f) for f in (FILE,EXTRA,ADDED,CACHE)]
    stored=np.concatenate([v['keys'] for v in old])
    assert np.unique(stored).size==len(stored)
    new=np.setdiff1d(target,stored,assume_unique=True)
    print('buyer identity pairs',len(target),len(new),flush=True)
    if not EDGE.exists():
        assert not verify
        x=extract(new)
        assert x.shape==(len(new),5,8) and np.isfinite(x).all()
        save(EDGE,keys=new,x=x,proof=src,seconds=time.perf_counter()-start,commit=commit())
    e=np.load(EDGE)
    assert e['proof'].tolist()==src and np.array_equal(e['keys'],new)
    if verify:
        r=np.linspace(0,len(new)-1,240,dtype=int)
        np.testing.assert_allclose(e['x'][r],extract(new[r]),atol=1.e-5)
    print('extended',round(float(e['seconds']),1),flush=True)

if __name__=='__main__':
    with threadpool_limits(3):run('--verify' in sys.argv)
