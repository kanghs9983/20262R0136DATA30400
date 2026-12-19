"""Fixed factorial combination, no fitting. Warm capacity is independently
predicted by the nested seat policy. Its occupants are selected by the
nested catalog admission model, using the newly predicted capacity."""
import sys,time
import numpy as np
from donor_seats import (D,V,TAGS as POLICIES,DEST,ANCHOR,model,proof,
                         datafile,sha,design,threadpool_limits,SOURCE)
from whole_admit import (TARGET,checkpoint,cache,apply,arrays,save,commit,proof as admission_proof)

TAGS=['deep','admission',*POLICIES[1:],*['joint_'+p for p in POLICIES[1:]]]
PRIMARY='joint_background'
FILE=D/'factorial.npz'
N=len(POLICIES)
def roots():return [sha(DEST),sha(TARGET),sha(ANCHOR),sha(SOURCE)]
def run(verify):
    t0=time.perf_counter()
    m=np.load(DEST)
    old=np.load(TARGET)
    assert m['tags'].tolist()==POLICIES and old['tags'][2]=='catalog'
    assert m['proof'].tolist()==proof()+[sha(model(i)) for i in range(4)]
    assert old['sources'].tolist()==admission_proof()+[sha(checkpoint(i)) for i in range(4)]
    z=np.load(SOURCE)
    q,p=z['q'],z['p']
    order=m['ranks']
    assert np.array_equal(q,m['q']) and np.array_equal(q,old['q'])
    assert np.array_equal(order[0],np.load(ANCHOR)['orders'][-1])
    g,_,tr,b,h=design()
    pred=np.full((2,N,len(q),10),-1,'i')
    pred[0]=np.take_along_axis(p[None],order[:,:,:10],2)
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        c=np.load(cache(v))
        support=c['keys'],c['values']
        for i in range(4):
            reader=dict(np.load(checkpoint(i)))
            for u,block in arrays(i,v,support):
                if u//2!=i:continue
                where=ix[h[q[ix]]==u]
                assert np.array_equal(block[0],q[where])
                for j in range(N):
                    a=apply(block,order[j,where],reader)
                    assert np.array_equal(a[0],pred[0,j,where])
                    pred[1,j,where]=a[2]
    assert np.array_equal(pred[1,0],old['pred'][2])
    out=np.concatenate([pred[:,0],pred[0,1:],pred[1,1:]])
    assert (out>=0).all() and (np.diff(np.sort(out,axis=2),axis=2)>0).all()
    if FILE.exists():
        f=np.load(FILE)
        assert f['roots'].tolist()==roots() and f['tags'].tolist()==TAGS
        assert np.array_equal(out,f['pred']) and f['primary']==PRIMARY
    else:
        assert not verify
        save(FILE,q=q,pred=out,roots=roots(),tags=TAGS,primary=PRIMARY,
             commit=commit(),seconds=time.perf_counter()-t0)
    print('locked',out.shape,sha(FILE)[:12],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run('--replay' in sys.argv)
