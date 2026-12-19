"""Reusable held-product C48 choice sets, prior to measuring outcomes.
Every decision is computed separately for its own visible reference state."""
from pathlib import Path
import sys,time
import numpy as np
from context_replay import A,D,model,output,receipt,sha,design,commit,save,threadpool_limits
from frontier_market import INDEX,source
from quota_intervention import path as frozen
from frontier_audit import F,read
from role_accounting import PREV

OUT=D/'held_menus.npz'
ROUTES=('race','link')
def sign():
    return [sha(Path(__file__)),sha(INDEX),sha(frozen('repeat')),sha(D/'recleared.npz'),
            *[sha(output(i,A)) for i in (1,2,3)]]
def build(check):
    start=time.perf_counter()
    _,_,tr,b,_=design()
    z=np.load(frozen('repeat'))
    same=np.load(D/'recleared.npz')
    proof=sign()
    assert proof[2]==read(F/'quota_context_repeat_result.json')['sha'] and proof[3]==read(PREV)['lock']
    assert np.load(INDEX)['source'].tolist()==source()
    q=tr[b[tr]!=0]
    p=z['candidates']
    np.testing.assert_array_equal(q,z['q'])
    n=len(q)
    scores=np.empty((4,n,50),'f')
    items=np.empty((4,n,50),'i')
    ind=np.empty((4,n,50),'i')
    cap=np.empty((4,n),'i')
    live=np.tile(z['eligible'].reshape(2,n,600),(2,1,1))
    assert live.sum(2).min()>=50
    for i in range(1,4):
        pick=b[q]==i
        a=np.load(output(i,A))
        assert a['origin']==sha(model(i,A))
        s=np.where(live[:,pick],a['s'].reshape(4,pick.sum(),600),-np.inf)
        ix=np.argsort(-s,axis=2,kind='stable')[:,:,:50]
        scores[:,pick]=np.take_along_axis(s,ix,axis=2)
        items[:,pick]=np.take_along_axis(p[pick][None],ix,axis=2)
        ind[:,pick]=ix
    assert np.isfinite(scores).all() and (np.diff(scores,axis=2)<=0).all()
    assert (np.diff(np.sort(items,axis=2),axis=2)>0).all()
    for k,r in enumerate(ROUTES):
        cap[2*k:2*k+2]=10-z[r+'_count'].reshape(2,n)
        expected=same[r+'_cold'][z['where']].reshape(2,n,10)
        np.testing.assert_array_equal(items[2*k:2*k+2,:,:10],expected)
        final=z[r][2].reshape(2,n,10)
        kept=(items[2*k:2*k+2,:,:,None]==final[:,:,None,:]).any(3)
        np.testing.assert_array_equal(kept,np.arange(50)<cap[2*k:2*k+2,:,None])
    data=dict(items=items,s=scores,pos=ind,cap=cap,q=q,proof=proof)
    if OUT.exists():
        old=np.load(OUT)
        for k,v in data.items():np.testing.assert_array_equal(v,old[k])
    else:
        assert not check
        save(OUT,**data,seconds=time.perf_counter()-start,commit=commit())
    print('exact cold decisions',n*4,'unique pairs',len(np.unique((np.int64(50000)*q[None,:,None]+items).ravel())),flush=True)

def get():
    a=np.load(OUT)
    assert a['proof'].tolist()==sign()
    return a
if __name__=='__main__':
    with threadpool_limits(2):build('--verify' in sys.argv)
