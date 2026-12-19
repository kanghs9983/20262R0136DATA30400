"""Matched folds with disjoint nested judges. No need to resample the C44 intervention."""
import sys,time
import numpy as np
from revelation_packet import views,proof,LOCAL,ROOT,sha,commit,save,threadpool_limits,design
HOME=ROOT/'replication'
HOME.mkdir(exist_ok=True)
def path(i):return HOME/f'panel{i}.npz' if i else LOCAL
def panel(i,verify=False):
    start=time.perf_counter()
    f=path(i)
    d=proof(i)
    if not f.exists() or (verify and i==0):
        seq,live,seen,bids=map(np.concatenate,zip(*views(i)))
        parts=dict(seq=seq,live=live,seen=seen,bids=bids)
        if f.exists():
            for k,v in parts.items():np.testing.assert_array_equal(v,np.load(f)[k])
        else:
            assert not verify
            save(f,**parts,inputs=d,seconds=time.perf_counter()-start,commit=commit())
    a=np.load(f)
    assert a['inputs'].tolist()==d
    g,_,tr,b,h=design()
    q=tr[a['seq']]
    train=tr[b[tr]!=i]
    test=tr[b[tr]==i]
    assert np.array_equal(np.sort(q[:len(train)]),train)
    assert np.array_equal(q[len(train):],np.tile(test,4))
    assert not np.intersect1d(g[train],g[test]).size
    assert not (a['seen']&~a['live']).any()
    return a
if __name__=='__main__':
    with threadpool_limits(2):
        for i in (1,2,3,0):
            a=panel(i,'--verify' in sys.argv)
            print(i,'views',len(a['seq']),flush=True)
