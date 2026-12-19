"""Measure the addressable tail with independent buyer nomination on TRAIN ONLY.
Save complete predictions before computing the miss intersection.
"""
import numpy as np
import time
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from relation_probe import DIR,N,design,individual,vectors,save,read,record,verified,threadpool_limits
from relation_memory import target,check
from scope_fit import D

MODES=['individual','buyers','displacement']
def nominate(d,x,rows,omit,only_buyers=False):
    z=np.load(target(omit))
    check(omit,z['ids'],z['control'],z['sim'])
    g=design()[0]
    w=z['sim'].clip(min=0)**2
    w/=w.sum(1,keepdims=True).clip(min=1.e-5)
    n=csr_matrix((w.ravel(),z['ids'].ravel(),np.arange(50001)*w.shape[1]),shape=(50000,len(x)))
    assert n[:,rows].nnz==0
    allowed=np.unique(n.indices)
    n=n[:,allowed]
    buy=n@x[allowed]
    topic=n@d[g[allowed]] if not only_buyers else None
    # Transport the listing by its neighborhood's empirical review shift.
    # No target labels, predicted weights or rank thresholds.
    out=[]
    for m in ([normalize(buy)] if only_buyers else [d,normalize(buy),normalize(d+buy-topic)]):
        batches=[]
        for a in range(0,len(rows),128):
            q=rows[a:a+128]
            s=x[q]@m.T
            top=np.argpartition(-s,299,axis=1)[:,:300]
            idx=(-np.take_along_axis(s,top,1)).argsort(1,kind='stable')
            batches.append(np.take_along_axis(top,idx,1).astype('i'))
        out.append(np.vstack(batches))
    return np.stack(out)

def run():
    verified()
    dest=DIR/'nominations.json'
    if dest.exists():return read(dest)
    g,f,tr,b,h=design()
    d=vectors('passage',50000)
    d=normalize(d-d.mean(0))
    x=individual()[0]
    x=normalize(normalize((x-x[f[:N]==0].mean((0,1))).reshape(-1,1024)).reshape(N,5,-1).mean(1))
    p=np.full((len(MODES),len(tr),300),-1,'i')
    for i in range(4):
        t=time.perf_counter()
        rows=tr[b[tr]==i]
        dst=DIR/f'proposal{i}.npz'
        if not dst.exists():
            preds=nominate(d,x,rows,(i,))
            save(dst,q=rows,items=preds,seconds=time.perf_counter()-t)
        a=np.load(dst)
        assert np.array_equal(rows,a['q'])
        p[:,b[tr]==i]=a['items']
        print('buyer gallery',i,round(float(a['seconds']),1),flush=True)
    assert p.min()>=0 and p.max()<50000 and (np.diff(np.sort(p),axis=2)>0).all()
    a=np.load(D/'community_race.npz')
    assert np.array_equal(a['q'],np.tile(tr,2))
    r=a['r'][-1].reshape(2,-1)
    hit=p==g[tr][None,:,None]
    rank=np.where(hit.any(2),hit.argmax(2)+1,301)
    result={}
    cuts=[10,50,300]
    for j,name in enumerate(MODES+['any']):
        rn=rank[j] if j<len(MODES) else rank.min(0)
        row={'hits':[int((rn<=k).sum()) for k in cuts]}
        for threshold in [10,50,300]:
            row[str(threshold)]=[np.sum((r>threshold)&(rn<=k),1).tolist() for k in cuts]
        result[name]=row
        print(name,row)
    return record(dest,result)
if __name__=='__main__':
    with threadpool_limits(4):run()
