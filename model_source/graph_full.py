"""Extend the same review-to-candidate graph over all natural 300 entrants."""
import time
import numpy as np
from graph_inputs import extract,origin,key,FILE,sha,save,R,threadpool_limits
from paired_review import EXTRA,inputs

ROOT=R/'graph_full'
ROOT.mkdir(exist_ok=True)
SOURCE=R/'oof_race/slate_train.npz'
ADDED=ROOT/'edges.npz'

def proof():
    return [sha(v) for v in (SOURCE,FILE,EXTRA)]

def universe():
    a=np.load(SOURCE)
    q,p,k=a['q'],a['p'],a['k']
    assert p.shape==(15358,300) and np.array_equal(*np.split(q,2))
    assert (np.diff(np.sort(p),axis=1)>0).all()
    prior=np.load(FILE)
    extra=np.load(EXTRA)
    assert prior['proof'].tolist()==origin() and extra['proof'].tolist()==inputs()
    keys=np.unique(key(q,p)[~k])
    old=np.r_[prior['keys'],extra['keys']]
    assert np.unique(old).size==len(old)
    return keys,old

def run():
    if ADDED.exists():return
    begin=time.perf_counter()
    keys,old=universe()
    new=np.setdiff1d(keys,old,assume_unique=True)
    print('total / missing graph edges',len(keys),len(new),flush=True)
    vals=extract(new)
    elapsed=time.perf_counter()-begin
    save(ADDED,keys=new,x=vals,proof=proof(),seconds=elapsed)
    print('seconds',round(elapsed,2))
if __name__=='__main__':
    with threadpool_limits(4):run()
