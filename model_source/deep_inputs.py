"""Extend the local review-edge index to the 12 inner 300-candidate slates."""
import time
import numpy as np
from graph_full import FILE,EXTRA,ADDED,key,proof,sha,extract,save,threadpool_limits
from deep_mirrors import ROOT,path

CACHE=ROOT/'extra_edges.npz'
def panels():
    for i in range(4):
        for j in range(4):
            if j!=i:yield path(i,j)

def evidence():
    return [sha(f) for f in [FILE,EXTRA,ADDED,*panels()]]

def run():
    if CACHE.exists():
        assert np.load(CACHE)['proof'].tolist()==evidence()
        return
    t=time.perf_counter()
    assert np.load(ADDED)['proof'].tolist()==proof()
    old=np.concatenate([np.load(f)['keys'] for f in [FILE,EXTRA,ADDED]])
    assert np.unique(old).size==len(old)
    lookup=[]
    for f in panels():
        a=np.load(f)
        lookup.append(key(a['q'],a['p'])[~a['k']])
    requested=np.unique(np.concatenate(lookup))
    to_add=np.setdiff1d(requested,old,assume_unique=True)
    print('unique and missing',len(requested),len(to_add),flush=True)
    prior=np.load(ADDED)
    ix=np.linspace(0,len(prior['keys'])-1,256,dtype=int)
    x=extract(np.r_[to_add,prior['keys'][ix]])
    np.testing.assert_allclose(x[len(to_add):],prior['x'][ix],atol=1.e-6,rtol=1.e-5)
    save(CACHE,x=x[:len(to_add)],keys=to_add,proof=evidence(),seconds=time.perf_counter()-t)
    print('extra features and 256 original pairs verified')

if __name__=='__main__':
    with threadpool_limits(3):run()
